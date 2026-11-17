"""ML-2026 group project package.

Sub-packages map one-to-one onto the four owned modules
(see ai_governance/CONTRIBUTIONS.md):

    Module 1  O   data, features      Data engineering & data quality
    Module 2  C   validation          Validation protocol & baseline
    Module 3  R   automl, models      AutoML pipeline v0.1 -> v0.3
    Module 4  A   evaluation          Advanced algorithm & evaluation
                  utils               shared

`TODO(M1)` markers throughout the code refer to these module numbers rather
than to names, so a swap of ownership only requires updating the table above
and in CONTRIBUTIONS.md instead of editing ~90 call sites.

Every public function here is implemented by a named owner who must be able to
explain it line by line at the oral defense (criterion 5, 3 pts). Do not paste
code you cannot explain.
"""

__version__ = "0.0.0"
