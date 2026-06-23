from localagent.commands import Command, CommandManager


def test_render_arguments():
    assert Command("x", "d", "Review: $ARGUMENTS").render("the diff") == "Review: the diff"


def test_render_positional():
    assert Command("x", "d", "$1 then $2").render("a b") == "a then b"


def test_manager_loads_with_frontmatter(tmp_path):
    (tmp_path / "hello.md").write_text("---\ndescription: Say hi\n---\nHello $ARGUMENTS")
    m = CommandManager(tmp_path)
    cmd = m.get("hello")
    assert cmd is not None
    assert cmd.description == "Say hi"
    assert cmd.render("world") == "Hello world"


def test_manager_global_and_project_layers(tmp_path):
    g = tmp_path / "global"
    p = tmp_path / "project"
    g.mkdir()
    p.mkdir()
    (g / "shared.md").write_text("global version")
    (p / "shared.md").write_text("project version")
    (g / "only_global.md").write_text("g")
    m = CommandManager([g, p])  # project overrides global by name
    assert m.get("shared").template == "project version"
    assert m.get("only_global") is not None
