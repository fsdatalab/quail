"""Qwen4 graph replay after a full chunk of prefill."""

import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a CUDA device")


@pytest.mark.parametrize("model", ["qwen4-35b-a3b-fp8", "qwen4-35b-a3b-nvfp4"])
def test_qwen4_classifies_a_document_across_a_full_chunk_and_a_replay(model):
    import quail

    device = "b200" if torch.cuda.get_device_capability()[0] == 10 else "h100-sxm"
    if model.endswith("-nvfp4") and device != "b200":
        pytest.skip("NVFP4 needs a B200")
    config = quail.EngineConfig(model=model, device=device)
    body = " paper" * 33150 + "\nThe final color is blue."
    table = pa.table({"id": [1], "body": [body]})
    with quail.Session(config) as session:
        session.register("papers", quail.DocumentProvider.from_table(
            table, id_col="id"))
        result = session.sql(
            "SELECT AI.CLASSIFY(PROMPT('What is the final color? {0}', p.body), "
            "ARRAY['red', 'blue']) AS color FROM papers p"
        ).run()
        assert result.collect().to_pylist() == [{"color": "blue"}]
