# Data folder

Place `shop_smart_ecommerce.csv` in this folder before running the notebook.

The notebook expects the file at:
```
shop_smart_ecommerce.csv
```
relative to wherever you launch Jupyter, so either:
- Run the notebook from this `data/` folder, or
- Update the `pd.read_csv(...)` path in the first cell to point here, e.g. `pd.read_csv("data/shop_smart_ecommerce.csv")`.

The dataset itself isn't included in this repo (keep raw data out of Git unless you're sure it's okay to share publicly).
