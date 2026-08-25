import sys, time; sys.path.insert(0,'.')
import numpy as np, pandas as pd
import torch
torch.set_default_dtype(torch.float64)

from features import engineer_features, ENGINEERED_FEATURES
from catboost_baseline import make_catboost
from nonisothermal_ode import NonIsothermalPFR, integrate_nonisothermal

train_df = pd.read_csv('data/train_dataset.csv')
test_df = pd.read_csv('data/test_dataset.csv')

INIT = [14.99, 44.0, 39.48, 138.4]

def get_pfr_inputs(df):
    tau = torch.tensor((df['length_m']/df['flow_rate_L_min']).values)
    Ti = torch.tensor(df['inlet_temperature_K'].values)
    Tj = torch.tensor(df['jacket_temperature_K'].values)
    conc = torch.tensor(df['concentration_mol_L'].values)
    flow = torch.tensor(df['flow_rate_L_min'].values)
    return tau, Ti, Tj, conc, flow

# 1. Train final PFR (corr_scale=0.4, the locked-in config) on FULL training data
torch.manual_seed(42)
tau_tr, Ti_tr, Tj_tr, conc_tr, flow_tr = get_pfr_inputs(train_df)
y_tr = torch.tensor(train_df['overall_yield'].values)

model = NonIsothermalPFR(*INIT, h0_init=2.0, p_init=0.3, hidden=8, corr_scale=0.4, activation="tanh")
opt = torch.optim.Adam(model.parameters(), lr=0.02)
n_epochs = 500
t0=time.time()
for ep in range(n_epochs):
    opt.zero_grad()
    pred = integrate_nonisothermal(model, tau_tr, Ti_tr, Tj_tr, conc_tr, flow_tr, n_steps=20)
    loss = torch.mean((pred - y_tr)**2)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step()
print(f'PFR (corr_scale=0.4) trained on full data in {time.time()-t0:.1f}s, final train RMSE: {loss.item()**0.5:.3f}')
print(f'fitted h0={torch.nn.functional.softplus(model._h0_raw).item():.3f}, p={model.p.item():.3f}')

with torch.no_grad():
    pfr_pred_train = integrate_nonisothermal(model, tau_tr, Ti_tr, Tj_tr, conc_tr, flow_tr, n_steps=20).numpy()

# 2. Fitting CatBoost on the PFR's residual, full engineered features
feat_train = engineer_features(train_df, t_eff_c=1.0)
X_train_eng = feat_train[ENGINEERED_FEATURES].values
residual_train = train_df['overall_yield'].values - pfr_pred_train

stack_model = make_catboost(seed=0)
stack_model.fit(X_train_eng, residual_train)

# 3. Prediction on TEST set
tau_te, Ti_te, Tj_te, conc_te, flow_te = get_pfr_inputs(test_df)
with torch.no_grad():
    pfr_pred_test = integrate_nonisothermal(model, tau_te, Ti_te, Tj_te, conc_te, flow_te, n_steps=20).numpy()

feat_test = engineer_features(test_df, t_eff_c=1.0)
X_test_eng = feat_test[ENGINEERED_FEATURES].values
residual_pred_test = stack_model.predict(X_test_eng)

final_pred_test = np.clip(pfr_pred_test + residual_pred_test, 0.0, 100.0)

print()
print('Test predictions summary:')
print(f'  min={final_pred_test.min():.3f}  max={final_pred_test.max():.3f}  mean={final_pred_test.mean():.3f}')
print(f'  n near-zero (<1.0): {(final_pred_test<1.0).sum()} / 50')

out = pd.DataFrame({'overall_yield': np.round(final_pred_test, 3)})
assert len(out) == 50, f"Expected 50 rows, got {len(out)}"
assert list(out.columns) == ['overall_yield']
out['overall_yield'] = out['overall_yield'].map(lambda x: f'{x:.3f}')
out.to_csv('submission/submission.csv', index=False)
print()
print('Saved to submission/submission.csv')
print(out.head(10))
print('...')
print(out.tail(5))
