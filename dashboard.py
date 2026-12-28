"""Standalone customer churn dashboard."""
import pandas as pd
import streamlit as st

from train_model import ROOT, fit_model

st.set_page_config(page_title="Churn analytics", layout="wide", page_icon="📊")
st.html("""
<style>
.stMainBlockContainer{max-width:1180px;padding-top:3.5rem}
[data-testid=stMetric],[data-testid=stVerticalBlockBorderWrapper] {background:white;border-radius:16px}
[data-testid=stMetric]{border:1px solid #dce4ea;padding:15px 20px}
[data-testid=stMetricValue]{font-weight:650;letter-spacing:-.04em}
h1{letter-spacing:-.045em}
.brand{display:flex;align-items:center;gap:10px;font-size:12px;letter-spacing:2px;color:#08766c;font-weight:750}
.brand i{width:7px;height:22px;background:#08766c;box-shadow:10px -5px #35ae9f,20px 3px #8bd6c7;margin:5px 24px 4px 0;border-radius:3px}
.ring{margin:12px auto;display:grid;place-items:center;width:166px;aspect-ratio:1;border-radius:50%;background:radial-gradient(closest-side,white 82%,transparent 83%),conic-gradient(var(--tone) var(--score),#edf1f5 0);font-size:32px;font-weight:700;letter-spacing:-1px}
.result{text-align:center;font-weight:700;font-size:18px}
.track{height:12px;border-radius:6px;background:#edf1f5;overflow:hidden;margin:7px 0 16px}
.row{display:flex;justify-content:space-between;font-size:14px}
</style>
<div class="brand"><i></i> CUSTOMER ANALYTICS</div>
""")
st.title("Churn dashboard")


@st.cache_resource(show_spinner="Fitting the churn model…")
def load_model():
    return fit_model()


model, transformer = load_model()
features = list(transformer.feature_names_in_)
base = pd.read_csv(ROOT / "test_data/all_customers.csv")


def validate(frame):
    if not len(frame) or len(frame) > 5000:
        raise ValueError("Choose a CSV with 1 to 5,000 customers.")
    needed = [x for x in features if x not in ("spend_per_month", "tenure_years")]
    missing = set(needed) - set(frame)
    if missing:
        raise ValueError("Missing fields: " + ", ".join(sorted(missing)))
    for field in ("tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"):
        values = pd.to_numeric(frame[field], errors="coerce")
        if not values.between(0, 1e10).all():
            raise ValueError(f"Check the numeric values in {field}.")
        frame[field] = values
    if not frame.SeniorCitizen.isin([0, 1]).all() or (frame.tenure % 1).any():
        raise ValueError("Use 0 or 1 for SeniorCitizen and whole months for tenure.")
    for field in needed:
        if base[field].dtype == object and not frame[field].isin(base[field].unique()).all():
            raise ValueError(f"Check {field} against the example CSV.")
    if "customerID" not in frame:
        frame["customerID"] = [f"Row {i+1}" for i in range(len(frame))]
    return frame


def score(frame):
    x = frame.copy()
    x["tenure_years"] = x.tenure / 12
    x["spend_per_month"] = x.TotalCharges / x.tenure.clip(lower=1)
    return model.predict_proba(transformer.transform(x[features]))[:, 1].round(6)


with st.expander("Data source  ·  Upload or download a CSV"):
    st.download_button("Download example CSV", base.to_csv(index=False), "customers.csv")
    upload = st.file_uploader("Replace the sample for this session", type="csv")
    st.caption("Use the example columns. The dashboard recalculates tenure years and average spend.")
try:
    data = validate(pd.read_csv(upload, dtype={"customerID": str}) if upload else base.copy())
except (ValueError, pd.errors.ParserError) as exc:
    st.error(str(exc))
    st.stop()

data["risk"] = score(data)
high = data.risk >= .5
st.caption(("Uploaded customers" if upload else "Sample customers") + "   /   Logistic regression   /   50% prediction threshold")
for col, (label, value) in zip(st.columns(4), [
    ("Customers", f"{len(data):,}"), ("Predicted to leave", f"{high.sum():,}"),
    ("Average churn risk", f"{data.risk.mean():.1%}"),
    ("Monthly charges at risk", f"${data.loc[high, 'MonthlyCharges'].sum():,.2f}"),
]):
    col.metric(label, value)

predict, overview, records = st.tabs(["Customer prediction", "Risk breakdown", "Customer list"])
with predict:
    left, right = st.columns([1.6, 1])
    with left.container(border=True):
        st.subheader("Customer profile")
        idx = st.selectbox("Customer ID", list(data.index), format_func=lambda i: str(data.at[i, "customerID"]))
        row = data.loc[idx].copy()
        a, b = st.columns(2)
        key = f"{idx}-{upload.file_id if upload else 'sample'}"
        contracts = ["Month-to-month", "One year", "Two year"]
        row["Contract"] = a.selectbox("Contract", contracts, contracts.index(row.Contract), key=key+"contract")
        row["tenure"] = b.number_input("Tenure (months)", 0, value=int(row.tenure), key=key+"months")
        row["MonthlyCharges"] = a.number_input("Monthly charges ($)", 0., value=float(row.MonthlyCharges), key=key+"monthly")
        row["TotalCharges"] = b.number_input("Total charges ($)", 0., value=float(row.TotalCharges), key=key+"total")
        with st.expander("Services and billing"):
            for name in ("PaymentMethod", "PaperlessBilling", "Partner", "Dependents"):
                opts = sorted(base[name].unique())
                row[name] = st.selectbox(name, opts, opts.index(row[name]), key=key+name)
            st.caption(f"Internet: {row.InternetService} · Phone: {row.PhoneService} · Support: {row.TechSupport}")
        if st.button("Reset profile", key=key+"reset"):
            for k in list(st.session_state):
                if k.startswith(key) and k != key+"reset":
                    del st.session_state[k]
            st.rerun()
    with right.container(border=True):
        st.subheader("Churn probability")
        risk = round(float(score(pd.DataFrame([row]))[0]), 6)
        tone, label = ("#c55a28", "Likely to leave") if risk >= .5 else ("#08766c", "Likely to stay")
        st.html(f'<div class="ring" style="--tone:{tone};--score:{risk:.4%}">{risk:.2%}</div><div class="result" style="color:{tone}">{label}</div>')
        st.write(f"Original risk **{row.risk:.2%}** · Change **{(risk-row.risk)*100:+.2f} pts**")
        st.caption("Edit a field to recalculate automatically. Changes only affect this preview.")
with overview:
    for col, field, title in zip(st.columns(2), ["Contract","InternetService"], ["Contract type","Internet service"]):
        with col.container(border=True):
            st.subheader(title)
            st.caption("Average predicted churn probability")
            for group, rows in data.groupby(field):
                pct = rows.risk.mean()
                st.html(f'<div class="row"><span>{group} ({len(rows)})</span><b>{pct:.1%}</b></div><div class="track"><div style="height:100%;background:#08766c;width:{pct:.3%}"></div></div>')
    st.caption("Monthly charges at risk are the sum of current monthly charges for customers scoring 50% or higher.")
with records:
    only = st.checkbox("Show only customers predicted to leave")
    table = data.loc[high if only else data.index, ["customerID","Contract","tenure","MonthlyCharges","risk"]].sort_values("risk", ascending=False)
    table["Prediction"] = table.risk.ge(.5).map({True:"Leave",False:"Stay"})
    table["Risk (%)"] = (table.pop("risk") * 100).round(2)
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button("Download predictions", table.to_csv(index=False), "churn_predictions.csv", "text/csv")
