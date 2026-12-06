use std::collections::{BTreeMap, BTreeSet};

use crate::physical::{Location, PhysicalGraph, PhysicalNode, PortRef};
use crate::topology::topological_nodes;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageInput {
    pub node_id: String,
    pub port: String,
    pub stage: Option<usize>,
    pub hashed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stage {
    pub key: String,
    pub nodes: Vec<String>,
    pub inputs: Vec<StageInput>,
    pub outputs: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
pub struct CutNode {
    pub id: String,
    pub role: Role,
    pub inputs: Vec<PortRef>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Role {
    Scan,
    HashJoin,
    Barrier(String),
    Keyed(String),
    Follows(String),
}

impl CutNode {
    pub fn of(node: &PhysicalNode) -> Self {
        let role = match node {
            PhysicalNode::Scan(_) => Role::Scan,
            PhysicalNode::HashJoin(_) => Role::HashJoin,
            PhysicalNode::Barrier(barrier) => Role::Barrier(barrier.attributes.next_anchor.clone()),
            PhysicalNode::AiJoin(join) => Role::Keyed(join.attributes.anchor.clone()),
            _ => {
                let mut aliases = node.spec_aliases();
                if aliases.len() < 2 {
                    aliases = node.document_aliases();
                }
                if aliases.is_empty() {
                    aliases = node.spec_aliases();
                }
                match aliases.as_slice() {
                    [alias] => Role::Keyed(alias.clone()),
                    _ => Role::Follows(aliases.first().cloned().unwrap_or_default()),
                }
            }
        };
        CutNode {
            id: node.id().to_string(),
            role,
            inputs: node
                .inputs()
                .iter()
                .map(|input| input.source.clone())
                .collect(),
        }
    }
}

pub fn compute_nodes(graph: &PhysicalGraph) -> Vec<usize> {
    let by_id: BTreeMap<&str, &PhysicalNode> =
        graph.nodes.iter().map(|node| (node.id(), node)).collect();
    let mut pending: Vec<&str> = graph
        .nodes
        .iter()
        .filter(|node| node.location() == Location::GpuExecutor || node.backend().is_some())
        .map(PhysicalNode::id)
        .collect();
    let mut compute = BTreeSet::new();
    while let Some(id) = pending.pop() {
        if compute.insert(id) {
            let inputs = by_id.get(id).map(|node| node.inputs()).unwrap_or_default();
            pending.extend(inputs.iter().map(|input| input.source.node_id.as_str()));
        }
    }
    topological_nodes(&graph.nodes)
        .into_iter()
        .filter(|index| compute.contains(graph.nodes[*index].id()))
        .collect()
}

pub fn stages(graph: &PhysicalGraph, gpus: usize) -> Result<Vec<Stage>, String> {
    crate::topology::validate_graph(&graph.nodes, &graph.root)?;
    let nodes: Vec<CutNode> = compute_nodes(graph)
        .into_iter()
        .map(|index| CutNode::of(&graph.nodes[index]))
        .collect();
    if gpus == 1 {
        return Ok(whole(&nodes));
    }
    cut(&nodes)
}

fn whole(nodes: &[CutNode]) -> Vec<Stage> {
    let (scans, inside): (Vec<&CutNode>, Vec<&CutNode>) =
        nodes.iter().partition(|node| node.role == Role::Scan);
    if inside.is_empty() {
        return Vec::new();
    }
    let mut inputs: Vec<StageInput> = Vec::new();
    for source in inside.iter().flat_map(|node| &node.inputs) {
        let input = StageInput {
            node_id: source.node_id.clone(),
            port: source.port.clone(),
            stage: None,
            hashed: false,
        };
        if scans.iter().any(|scan| scan.id == source.node_id) && !inputs.contains(&input) {
            inputs.push(input);
        }
    }
    vec![Stage {
        key: String::new(),
        nodes: inside.iter().map(|node| node.id.clone()).collect(),
        inputs,
        outputs: Vec::new(),
    }]
}

pub fn cut(nodes: &[CutNode]) -> Result<Vec<Stage>, String> {
    let mut stages: Vec<Stage> = Vec::new();
    let mut reads: Vec<BTreeSet<usize>> = Vec::new();
    let mut stage_of: BTreeMap<&str, usize> = BTreeMap::new();
    let rows = |key: &str| format!("rows:{key}");
    for node in nodes {
        let producers: Vec<usize> = node
            .inputs
            .iter()
            .filter_map(|input| stage_of.get(input.node_id.as_str()).copied())
            .collect();
        let (key, joined) = match &node.role {
            Role::Scan | Role::HashJoin => continue,
            Role::Barrier(key) => (key.clone(), None),
            Role::Keyed(key) => (
                key.clone(),
                node.inputs
                    .iter()
                    .filter(|input| input.port == rows(key))
                    .find_map(|input| stage_of.get(input.node_id.as_str()).copied())
                    .filter(|stage| stages[*stage].key == *key),
            ),
            Role::Follows(alias) => match producers.first() {
                Some(stage) => (stages[*stage].key.clone(), Some(*stage)),
                None => (alias.clone(), None),
            },
        };
        let joined = joined.filter(|stage| {
            producers
                .iter()
                .all(|producer| producer == stage || !reaches(&reads, *producer, *stage))
        });
        let stage = joined.unwrap_or_else(|| {
            stages.push(Stage {
                key,
                nodes: Vec::new(),
                inputs: Vec::new(),
                outputs: Vec::new(),
            });
            reads.push(BTreeSet::new());
            stages.len() - 1
        });
        reads[stage].extend(producers.into_iter().filter(|producer| *producer != stage));
        stages[stage].nodes.push(node.id.clone());
        stage_of.insert(&node.id, stage);
    }
    for node in nodes.iter().filter(|node| node.role == Role::HashJoin) {
        let reader = nodes
            .iter()
            .find(|reader| reader.inputs.iter().any(|input| input.node_id == node.id));
        if let Some(stage) = reader.and_then(|reader| stage_of.get(reader.id.as_str()).copied()) {
            stage_of.insert(&node.id, stage);
            stages[stage].nodes.push(node.id.clone());
        }
    }
    let position: BTreeMap<&str, usize> = nodes
        .iter()
        .enumerate()
        .map(|(index, node)| (node.id.as_str(), index))
        .collect();
    let scans: BTreeSet<&str> = nodes
        .iter()
        .filter(|node| node.role == Role::Scan)
        .map(|node| node.id.as_str())
        .collect();
    for index in 0..stages.len() {
        stages[index].nodes.sort_by_key(|id| position[id.as_str()]);
        let mut inputs: Vec<StageInput> = Vec::new();
        for id in stages[index].nodes.clone() {
            let node = &nodes[position[id.as_str()]];
            for source in &node.inputs {
                let from = stage_of.get(source.node_id.as_str()).copied();
                if from == Some(index) {
                    continue;
                }
                if from.is_none() && !scans.contains(source.node_id.as_str()) {
                    return Err(format!(
                        "{:?} reads {:?}.{:?}, which no scan or stage writes",
                        id, source.node_id, source.port
                    ));
                }
                let input = StageInput {
                    node_id: source.node_id.clone(),
                    port: source.port.clone(),
                    stage: from,
                    hashed: source.port == rows(&stages[index].key),
                };
                if !inputs.contains(&input) {
                    inputs.push(input);
                }
            }
        }
        for input in &inputs {
            if let Some(from) = input.stage {
                let output = (input.node_id.clone(), input.port.clone());
                if !stages[from].outputs.contains(&output) {
                    stages[from].outputs.push(output);
                }
            }
        }
        stages[index].inputs = inputs;
    }
    Ok(stages)
}

fn reaches(reads: &[BTreeSet<usize>], from: usize, to: usize) -> bool {
    let mut pending = vec![from];
    let mut seen = BTreeSet::new();
    while let Some(stage) = pending.pop() {
        if stage == to {
            return true;
        }
        if seen.insert(stage) {
            pending.extend(reads[stage].iter().copied());
        }
    }
    false
}
