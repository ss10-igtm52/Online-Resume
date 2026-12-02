# Marketing Mix Modelling & Budget Optimisation

A decision intelligence portfolio project by Swati Sarin.

## Business problem
How should a marketing team redistribute a fixed weekly media budget to maximise projected leads? This demonstration uses 156 synthetic weeks (2023–2025) across Search, Social, Video and Display.

## Approach
- Geometric adstock and exponential saturation with fixed illustrative channel parameters.
- Non-negative linear regression with seasonality and promotion controls.
- Chronological 80/20 train/test split, evaluated using R² and MAE.
- Constrained numerical optimisation with a fixed budget and channel allocations within ±50% of the baseline mix.
- Streamlit dashboard for budget scenarios, response curves and CSV exports.

## Run locally
```bash
pip install -r requirements.txt
python engine.py
streamlit run app.py
```

## Interpretation and limitations
The optimiser maximises steady-state modelled incremental media leads, not revenue or financial ROI. The baseline uses the historical channel mix scaled to the selected budget. Results are synthetic projections, not actual client outcomes or causal evidence. Fixed transformation parameters are known simulation assumptions, not estimated from real data. Production use requires parameter calibration, causal validation, uncertainty analysis, and commercial constraints.

## Repository structure
- `engine.py`: data generation, modelling and optimisation
- `app.py`: interactive dashboard
- `sample_data.csv`: reproducible synthetic dataset
- `requirements.txt`: dependencies

No proprietary client data is included.
