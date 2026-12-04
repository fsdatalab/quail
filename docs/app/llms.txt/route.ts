import type * as PageTree from 'fumadocs-core/page-tree';
import { appName, siteDescription, siteUrl } from '@/lib/shared';
import { source } from '@/lib/source';

export const revalidate = false;

function formatItem(label: string, description: string, indent: number): string {
  const prefix = '  '.repeat(indent);
  const trimmed = description.trim();
  return trimmed.length > 0 ? `${prefix}- ${label}: ${trimmed}` : `${prefix}- ${label}`;
}

function formatLink(title: string, url: string): string {
  const escapedTitle = title.replace(/([[\]])/g, '\\$1');
  const escapedUrl = url.replace(/([()])/g, '\\$1');
  return `[${escapedTitle}](${escapedUrl})`;
}

function nodeName(node: PageTree.Node): string {
  if (node.type === 'page') {
    const page = source.getNodePage(node);
    if (page?.data.title) return page.data.title;
  } else if (node.type === 'folder') {
    const meta = source.getNodeMeta(node);
    if (meta?.data.title) return meta.data.title;
  }
  return typeof node.name === 'string' ? node.name : '';
}

function nodeDescription(node: PageTree.Item | PageTree.Folder): string {
  if (node.type === 'page') {
    const page = source.getNodePage(node);
    if (page?.data.description) return page.data.description;
  } else {
    const meta = source.getNodeMeta(node);
    if (meta?.data.description) return meta.data.description;
  }
  return typeof node.description === 'string' ? node.description : '';
}

function formatNode(node: PageTree.Node, indent: number): string {
  switch (node.type) {
    case 'page':
      return formatItem(
        formatLink(nodeName(node), `${siteUrl}${node.url}`),
        nodeDescription(node),
        indent,
      );
    case 'folder': {
      const lines = [formatItem(nodeName(node), nodeDescription(node), indent)];
      if (node.index) lines.push(formatNode(node.index, indent + 1));
      for (const child of node.children) lines.push(formatNode(child, indent + 1));
      return lines.join('\n');
    }
    case 'separator':
      return `\n${formatItem(`**${nodeName(node) || 'Separator'}**`, '', indent)}`;
  }
}

export function GET() {
  const pageTree = source.getPageTree();
  const title = typeof pageTree.name === 'string' ? pageTree.name : appName;
  const lines = [`# ${title}`, '', `> ${siteDescription}`, ''];
  for (const child of pageTree.children) {
    lines.push(formatNode(child, 0));
  }
  return new Response(`${lines.join('\n')}\n`, {
    headers: { 'Content-Type': 'text/plain; charset=utf-8' },
  });
}
