"""Full-engine browser certification against a real loopback HTTP server."""
import json
import math
import os
import sys
from pathlib import Path
from urllib.request import urlopen
from playwright.sync_api import sync_playwright, expect

BASE = "http://127.0.0.1:8000"
OUT = Path("certification-evidence")
OUT.mkdir(exist_ok=True)
def api(path):
    with urlopen(BASE + "/api/" + path, timeout=60) as response:
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
        return json.load(response)
assert api("health") == {"status":"ready","mode":"engine"}
overview = api("overview")
assert (overview["source_rows"],overview["validated_rows"],overview["tickers"],overview["excluded_rows"]) == (93612,93435,31,177)
symbols = api("tickers")
assert len(symbols) == 31 and "AAPL" in symbols
market = api("market/AAPL?start=2017-12-01&end=2017-12-31")
assert market["rows"] and all(row["Date"].startswith("2017-12") for row in market["rows"])
assert all(row["MA_20"] is not None for row in market["rows"])
for target in ("close_to_close","next_open_to_close"):
    model = api("bayesian?target="+target+"&ticker=AAPL")
    assert model["rows"] and all(row["Name"]=="AAPL" for row in model["rows"])
    for name in ("baseline","enhanced"):
        cpt=model[name]["inspection"]["cpt"]
        assert cpt and all(math.isclose(row["up"]+row["down"],1,abs_tol=1e-12) for row in cpt)
    walk=api("walk-forward?target="+target)
    assert len(walk["folds"])==5 and walk["holdout_observations"]==46162
    expected=json.loads(Path("docs/expected_walk_forward_folds.json").read_text())[target]
    assert walk["folds"]==expected
regimes=api("regimes")
assert regimes["train_counts"]=={"0":430,"1":574,"2":759}
assert regimes["test_counts"]=={"0":132,"1":166,"2":302}
assert len(regimes["rows"])>600
for bps,pnl,comparator in ((0,29.10,53.07),(10,18.95,52.96),(25,3.71,52.78)):
    replay=api("strategy?bps="+str(bps))
    assert round(replay["policy_pnl"],2)==pnl and round(replay["comparator_pnl"],2)==comparator
    assert replay["ledger"] and len(replay["training_rewards"])==75
    assert round(replay["ledger"][-1]["policy_pnl"],2)==pnl
assert api("integrity")["walk_forward_reexecuted"] is True
print("Full-engine HTTP numerical and provenance checks passed",flush=True)

with sync_playwright() as p:
    browser=p.chromium.launch()
    page=browser.new_page(viewport={"width":1440,"height":1000},device_scale_factor=1)
    errors=[]; csp=[]; failed=[]
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.on("console",lambda m:csp.append(m.text) if m.type=="error" and ("Content Security Policy" in m.text or "Refused to" in m.text) else None)
    page.on("requestfailed",lambda r:failed.append(r.url+" "+str(r.failure)))
    page.goto(BASE,wait_until="networkidle",timeout=120000)
    expect(page.locator("#mode")).to_have_text("DATA READY", timeout=120000)
    assert page.locator("#notice").is_hidden()
    def ready(title,min_charts=0):
        page.get_by_role("heading",name=title,exact=True).first.wait_for(timeout=120000)
        if min_charts:
            page.locator(".js-plotly-plot").nth(min_charts-1).locator(".main-svg").first.wait_for(state="visible",timeout=120000)
        page.wait_for_load_state("networkidle",timeout=120000)
        assert not page.locator("#content .error").count()
        assert not page.locator("#content .empty").count()
        assert not errors and not csp, (errors,csp)
    ready("Market explorer",5)
    page.screenshot(path=OUT/"markov-market-explorer.png",full_page=True)
    page.locator("input[type=date]").first.fill("2017-12-01")
    page.get_by_text("Apply date range",exact=True).click()
    page.wait_for_load_state("networkidle",timeout=120000)
    ready("Market explorer",5)
    page.locator("[data-page=bayesian]").click()
    ready("Bayesian prediction",1)
    page.get_by_text("Bayesian network and probability tables",exact=True).wait_for()
    page.locator("#content select").last.select_option("enhanced")
    page.screenshot(path=OUT/"markov-bayesian.png",full_page=True)
    page.locator("#content select").first.select_option("next_open_to_close")
    ready("Bayesian prediction",1)
    selected = api("bayesian?target=next_open_to_close&ticker=AAPL")
    for key in ("baseline", "enhanced"):
        delta = selected[key]["test"]["accuracy"] - selected["majority_accuracy"]
        comparison = "exceeds" if delta > 0 else "trails" if delta < 0 else "matches"
        expect(page.locator("#content .note").last).to_contain_text(f"{key.capitalize()} {comparison} the majority benchmark")
    page.locator("[data-page=regimes]").click()
    ready("Market regimes",3)
    page.screenshot(path=OUT/"markov-regimes.png",full_page=True)
    page.locator("[data-page=strategy]").click()
    ready("Strategy replay",3)
    page.get_by_text("$29.10",exact=True).first.wait_for(timeout=120000)
    page.screenshot(path=OUT/"markov-strategy-replay.png",full_page=True)
    page.locator("#content select").select_option("25")
    page.get_by_text("$3.71",exact=True).first.wait_for(timeout=120000)
    ready("Strategy replay",3)
    page.locator("[data-page=walk]").click()
    ready("Walk-forward research",2)
    page.locator("#content select").first.select_option("close_to_close")
    page.get_by_text("51.96%",exact=True).first.wait_for(timeout=120000)
    ready("Walk-forward research",2)
    page.screenshot(path=OUT/"markov-research-validation.png",full_page=True)
    page.locator("[data-page=integrity]").click()
    ready("Data & reproducibility")
    page.get_by_text("Source file checksums",exact=True).wait_for(timeout=120000)
    page.set_viewport_size({"width":390,"height":844})
    page.locator("[data-page=strategy]").click()
    ready("Strategy replay",3)
    # Keep the original width assertion. Record real DOM geometry on failure.
    cdp = page.context.new_cdp_session(page)
    def verify_width(label):
        layout = cdp.send("Page.getLayoutMetrics")
        root = cdp.send("DOM.getDocument")["root"]["nodeId"]
        bounds = {}
        for selector in ("body", ".sidebar", "nav", "main", "#content", ".metrics", ".cols", ".table-scroll"):
            node = cdp.send("DOM.querySelector", {"nodeId": root, "selector": selector})["nodeId"]
            if node:
                try:
                    model = cdp.send("DOM.getBoxModel", {"nodeId": node})["model"]
                    bounds[selector] = {"width": model["width"], "border": model["border"]}
                except Exception as exc:
                    bounds[selector] = {"diagnostic_error": str(exc)}
        record = {"label": label, "layout": layout, "elements": bounds}
        with (OUT/"responsive-geometry.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record)+"\n")
        print("Responsive geometry", label, layout["cssContentSize"]["width"], layout["cssLayoutViewport"]["clientWidth"], flush=True)
        assert layout["cssContentSize"]["width"] <= layout["cssLayoutViewport"]["clientWidth"] + 2, record
    for width in (320, 390, 480, 768, 900, 1440):
        page.set_viewport_size({"width":width,"height":844})
        page.wait_for_timeout(350)  # Plotly responsive resize debounce.
        verify_width("strategy-"+str(width))
    page.set_viewport_size({"width":390,"height":844})
    page.wait_for_timeout(350)
    verify_width("strategy-mobile-capture")
    page.screenshot(path=OUT/"markov-mobile.png",full_page=True)
    for view, title, charts in (("market","Market explorer",5),("bayesian","Bayesian prediction",1),("regimes","Market regimes",3),("walk","Walk-forward research",2),("integrity","Data & reproducibility",0)):
        page.locator("[data-page="+view+"]").click()
        ready(title, charts)
        verify_width(view+"-390")
    assert not errors and not csp and not failed,(errors,csp,failed)
    browser.close()
print("All six full-engine views, browser controls, responsive layout, HTTP and CSP passed",flush=True)
