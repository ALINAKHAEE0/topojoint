from streamlit.testing.v1 import AppTest


def test_inspector_failure_and_baseline():
    ui = AppTest.from_file("../app/demo.py", default_timeout=45).run()
    assert not ui.exception and ui.success
    ui.selectbox[0].select(0)
    ui.selectbox[1].select("GINE")
    ui.run()
    assert not ui.exception and ui.error and not ui.success
    assert "INCOMPATIBLE" in ui.error[0].value
