# HR Attrition Dashboard

People rarely quit without warning signs. This project looks at which teams lose the most staff, what separates those who leave from those who stay, and which drivers HR can actually influence.

**Live case study:** https://jayd409.github.io/projects/hr-attrition-dashboard/

## Business question
Which employees are most likely to leave, and which factors can HR influence?

## Approach
- Analyses attrition by department, job level and salary with SQL.
- Engineers features (any overtime, first-year employee, department and level flags) and trains a class-balanced logistic regression on 80% of employees.
- Evaluates on the held-out 20% with AUC, precision and recall.

## Key results
- 2,000 employees with a 22.4% attrition rate.
- Sales (26.3%) and IT (26.0%) lose the most staff; R&D the fewest (17.3%).
- Working any overtime is the strongest driver in the model.
- Test AUC 0.674: the model catches 59.0% of leavers, with 27.7% of flagged employees actually leaving. The simulated data is deliberately noisy, so this is a modest model.

## Data
Simulated with a fixed random seed, so every run produces identical results.

## How to run
Requires Python 3.9 or newer.

```bash
git clone https://github.com/jayd409/hr-attrition-dashboard.git
cd hr-attrition-dashboard
pip install -r requirements.txt
python main.py
```

Then open `outputs/hr_dashboard.html` in a browser.

## Outputs
- `outputs/hr_dashboard.html`
- `outputs/data.db` (SQLite database)

## Project structure
```
.gitignore
main.py
requirements.txt
src/analysis.py
src/attrition_charts.py
src/attrition_data.py
src/database.py
src/model.py
src/utils.py
```

## Tech stack
Python, pandas, NumPy, SQLite, Matplotlib, Seaborn

## Author
Jay Desai · [desai.p.jay@gmail.com](mailto:desai.p.jay@gmail.com) · [Portfolio](https://jayd409.github.io) · [GitHub](https://github.com/jayd409)
