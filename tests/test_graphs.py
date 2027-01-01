import pytest

from comfyui_nodes import NODE_CLASS_MAPPINGS
from rld_h3_turbo import build_graph, PRESETS, refvsr_graph
from rld_h3_turbo.client import Comfy


def check_graph(graph):
    done = set()

    def walk(key, stack):
        assert key not in stack
        if key in done:
            return
        for value in graph[key]["inputs"].values():
            if isinstance(value, list):
                target, port = value
                assert isinstance(port, int) and port >= 0
                walk(target, stack | {key})
        done.add(key)

    for k in graph:
        walk(k, set())


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("size", [480, 720])
def test_graph(name, size):
    g = build_graph("rotate", ["a.png", "b.png"], preset=name, resolution=size, project="demo")
    check_graph(g)
    assert g["spark"]["class_type"] == "BlockSparseAttention"
    assert g["spark"]["inputs"]["selection"] == "spark-attn"
    assert g["spark"]["inputs"]["selection.keep_percent"] == 20
    assert g["shift"]["inputs"]["shift_video"] == 12
    assert g["cond"]["inputs"]["width"] == (704 if size == 720 else 480)
    s = g["schedule"]["inputs"]
    assert s["steps"] == (4 if name == "hq_4step" else 3)
    assert s["final_step_size_scale"] == (0.5 if s["steps"] == 4 else 1/3)
    assert s["model"] == g["guider"]["inputs"]["model"]
    assert PRESETS[name].keep_hot
    if name.startswith("prefixstream"):
        assert g["context"]["inputs"]["model"] == ["spark", 0]
        assert g["config"]["inputs"]["continuation_frames"] == "22"
        assert g["cond"]["inputs"]["length"] == 175
        assert g["sample"]["inputs"]["latent_image"] == ["context", 3]
        assert PRESETS[name].seam_morph == 3
        assert g["save"]["inputs"]["cache"]
    else:
        assert g["cond"]["inputs"]["length"] == 124
        assert "context" not in g
    required = NODE_CLASS_MAPPINGS["H3FastSaveVideo"].INPUT_TYPES()["required"]
    assert required.keys() == g["save"]["inputs"].keys()


def test_1080_route():
    g = refvsr_graph("a.mp4", "a.png", "portrait")
    check_graph(g)
    assert g["prep"]["inputs"]["scale"] == 2
    assert g["vsr"]["inputs"]["steps"] == 2
    assert g["cond"]["inputs"]["reference_1"] == ["ref", 0]
    assert g["save"]["inputs"]["video"] == ["finish", 0]


@pytest.mark.parametrize("refs", [[], "a.png", ["a.png"]*10])
def test_reject_bad_refs(refs):
    with pytest.raises(ValueError):
        build_graph("x", refs)


def test_filter_preserves_user_and_root_images_without_mutation():
    refs = [{"kind": "video"}, {"kind": "image", "_minimax_root_ref2v": True},
            {"kind": "video", "_minimax_root_ref2v": True}]
    data = [[None, {"minimax_refs": refs}]]
    result, = NODE_CLASS_MAPPINGS["RLDH3Keys"]().select(data)
    assert result[0][1]["minimax_refs"] == refs[:2]
    assert len(data[0][1]["minimax_refs"]) == 3


def test_hot_client_does_not_clear_models(tmp_path, monkeypatch):
    c = Comfy(tmp_path)
    c.outputs.mkdir()
    (c.outputs / "out.mp4").touch()
    calls = []

    def request(route, body=None):
        calls.append(route)
        if route == "/prompt":
            return {"prompt_id": "test"}
        if route.startswith("/history"):
            return {"test": {"outputs": {"save": {"videos": [{"filename": "out.mp4"}]}}}}

    monkeypatch.setattr(c, "request", request)
    for _ in range(2):
        c.shot("test", ["a.png"])
    assert calls == ["/prompt", "/history/test"]*2
    c.render({}, keep_hot=False)
    assert calls[-3] == "/free"


def test_refiner_adapts_to_server_schema():
    schema = {
        "ModelAttentionBackend": {"input": {"required": {
            "model": ["MODEL"], "attention": [["comfy kitchen attention"]]}}},
        "SaveVideo": {"input": {"required": {"format": [["mp4"]], "codec": [["h264"]]}}},
    }
    g = refvsr_graph("x.mp4", "x.png", "studio", schema=schema)
    check_graph(g)
    assert g["spark"]["inputs"]["model"] == ["backend", 0]
    assert g["save"]["inputs"]["codec"] == "h264"
    assert "format.codec" not in g["save"]["inputs"]


def test_bridge_payload_and_explicit_context():
    import json
    g = build_graph("new pose", ["a.png"], preset="prefixstream_reshoot",
                    project="edit", selection="previous", bridge={"rejoin_clip_id": "next"})
    picker = g["picker"]["inputs"]
    assert picker["clip_selection"] == "previous"
    assert json.loads(picker["bridge_selection"])["rejoin_clip_id"] == "next"
