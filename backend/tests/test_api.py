from types import SimpleNamespace

import pytest

FRONTEND_FIELDS = {"name", "projected_points", "avg_points", "week", "opponent", "reasons"}


def predict(client, p1, p2, **params):
    r = client.get("/predict", params={"player1": p1, "player2": p2, **params})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.parametrize("fmt", ["ppr", "half_ppr", "standard"])
@pytest.mark.parametrize(
    "p1,p2",
    [
        ("Josh Allen", "Lamar Jackson"),
        ("Saquon Barkley", "Derrick Henry"),
        ("Ja'Marr Chase", "Justin Jefferson"),
        ("George Kittle", "Travis Kelce"),
    ],
)
def test_normal_matchup_uses_the_model(api, client, p1, p2, fmt):
    body = predict(client, p1, p2, format=fmt, week=8)
    assert body["source"] == "model"
    assert {"winner", "margin", "summary", "week", "format"} <= body.keys()
    for d in body["details"]:
        assert d["source"] == "model"
        assert FRONTEND_FIELDS <= d.keys()
        # The number returned is the network's own output, only rounded.
        proj = api.PREDICTOR.project(api.PREDICTOR.player_games(d["name"]), 8, fmt)
        assert d["projected_points"] == round(proj.points, 2)


def test_bye_week_is_zero(client):
    # Buffalo's 2024 bye was week 12.
    body = predict(client, "Josh Allen", "Jared Goff", week=12)
    allen, goff = body["details"]
    assert (allen["projected_points"], allen["opponent"]) == (0.0, "BYE")
    assert (allen["source"], allen["fallback_reason"]) == ("fallback", "bye_week")
    assert goff["source"] == "model"
    assert body["winner"] == "Jared Goff"


def test_no_earlier_games_is_a_labeled_fallback(client):
    body = predict(client, "Josh Allen", "Lamar Jackson", week=1)
    assert body["source"] == "fallback"
    for d in body["details"]:
        assert (d["source"], d["fallback_reason"]) == ("fallback", "no_prior_games")
        assert "model could not run" in d["reasons"][0]
    assert "No recommendation" in body["summary"]


def test_gemini_cannot_change_the_number(api, client, monkeypatch):
    before = predict(client, "Josh Allen", "Lamar Jackson", week=8)
    prompts = []

    def generate_content(model, contents):
        prompts.append(contents)
        return SimpleNamespace(text="Start Lamar Jackson, projected 99 points!")

    fake = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    monkeypatch.setattr(api, "client", fake)
    after = predict(client, "Josh Allen", "Lamar Jackson", week=8)

    assert after["summary"].startswith("Start Lamar Jackson, projected 99")
    assert {k: v for k, v in after.items() if k != "summary"} == {
        k: v for k, v in before.items() if k != "summary"
    }
    assert "neural network" in prompts[0]
    assert "bump" not in prompts[0].lower() and "bonus" not in prompts[0].lower()


def test_bad_input(client):
    params = {"player1": "Josh Allen", "player2": "Nobody Real"}
    assert client.get("/predict", params=params).status_code == 404
    params = {"player1": "Josh Allen", "player2": "Lamar Jackson", "format": "banana"}
    assert client.get("/predict", params=params).status_code == 422


def test_compare_supports_half_ppr(client):
    r = client.get(
        "/compare",
        params={"player1": "Josh Allen", "player2": "Lamar Jackson", "format": "half_ppr", "week": 8},
    )
    assert r.status_code == 200
    assert r.json()["history"] and max(h["week"] for h in r.json()["history"]) < 8
