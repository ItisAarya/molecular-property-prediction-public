# demo-assets

Files the hosted Streamlit demo needs but `main` does not carry: the eight trained
`deploy_proposed` checkpoints and the featurisation and calibration data they were fitted
with. They are kept on this orphan branch so that cloning `main` stays small.

`app/demo_assets.py` on `main` downloads them from a pinned commit of this branch and checks
every file against the SHA-256 in `app/demo_assets.json`. To rebuild them yourself, follow
"Predicting a molecule you type in" in the main README.
