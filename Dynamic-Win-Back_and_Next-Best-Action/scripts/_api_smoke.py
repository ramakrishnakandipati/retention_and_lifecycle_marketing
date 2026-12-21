import sys, json
sys.path.insert(0, ".")
from api.app import app
c = app.test_client()
print(c.get("/health").status_code)
r = c.post("/api/v1/decide", json={"user_id":"s1","days_dormant":400,"historical_ltv":600,"gross_margin_rate":0.4,"policy":"linear_ts"})
print(r.status_code, r.get_json()["selected_arm"]["label"], r.get_json()["latency_ms"])
print(c.post("/api/v1/decide", json={"days_dormant":-1}).status_code)
print(c.post("/api/v1/feedback", json={"user_id":"s1","arm_id":r.get_json()["arm_id"],"converted":True,"gross_margin":40}).get_json())
print(c.post("/api/v1/evaluate_ope", json={"n_bootstrap":100,"max_rows":5000}).status_code)
print(json.dumps(c.post("/api/v1/generate_copy", json={"days_dormant":400,"historical_ltv":600,"gross_margin_rate":0.4}).get_json(), indent=1)[:900])
print(c.get("/apidocs/").status_code, c.get("/apispec.json").status_code)
