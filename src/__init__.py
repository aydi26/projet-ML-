"""ML-2026 group project package.

Sub-packages map one-to-one onto the four owned modules
(see ai_governance/CONTRIBUTIONS.md):

    data, features      -> Module 1  Data engineering & data quality
    validation          -> Module 2  Validation protocol & baseline
    automl, models      -> Module 3  AutoML pipeline v0.1 -> v0.3
    evaluation          -> Module 4  Advanced algorithm & evaluation
    utils               -> shared

Every public function here is implemented by a named owner who must be able to
explain it line by line at the oral defense (criterion 5, 3 pts). Do not paste
code you cannot explain.
"""

__version__ = "0.0.0"
