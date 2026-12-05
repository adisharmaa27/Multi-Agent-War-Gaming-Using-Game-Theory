from streamlit.testing.v1 import AppTest


def fresh():
    return AppTest.from_file("app.py", default_timeout=60).run()


def test_app_runs_with_five_tabs():
    at = fresh()
    assert not at.exception
    assert len(at.tabs) == 5


def test_changing_beliefs_and_fog_runs_clean():
    at = fresh()
    at.sidebar.slider(key="rb_High").set_value(80).run()
    assert not at.exception
    at.sidebar.slider(key="fog").set_value(0.6).run()
    assert not at.exception


def test_editing_a_payoff_updates_the_model():
    at = fresh()
    key = "pay_0_Red High vs Blue High_Attack_Withdraw_r"
    at.number_input(key=key).set_value(9.0).run()
    assert not at.exception
    assert at.session_state.cfg["payoffs"]["Red High vs Blue High"]["Attack/Withdraw"][0] == 9.0


def test_no_pure_equilibrium_case_renders():
    at = fresh()
    for lvl, v in (("High", 0), ("Medium", 0), ("Low", 100)):
        at.sidebar.slider(key=f"rb_{lvl}").set_value(v)
    for lvl, v in (("High", 60), ("Medium", 0), ("Low", 40)):
        at.sidebar.slider(key=f"br_{lvl}").set_value(v)
    at.run()
    assert not at.exception
    assert any("Approximate" in m.value for m in at.metric)


def test_reset_button_restores_defaults():
    at = fresh()
    at.sidebar.slider(key="rb_High").set_value(90).run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert at.session_state.cfg["red_belief"]["High"] == 30
