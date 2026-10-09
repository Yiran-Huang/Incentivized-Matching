- `main0.py` to `main9.py`: Generate results for the arm-quota sensitivity analysis (**Figure EC.5**).

Only `main9.py` is included. Renaming it to `main<i>.py` sets each arm's quota to $`i+1`$.

To reproduce the figure, run the scripts for $`i=0,\ldots,9`$. Once all results have been automatically saved, enter the `plots` folder in the root directory and run `generate_figures`.