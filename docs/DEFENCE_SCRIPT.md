# Defence script · Group 1 · ML-2026

Format: 4 × 3 minutes, one speaker per module, then the professor's questions.
Deck (9 slides): https://claude.ai/artifact/Nx5k6XsKwPuszVAvCkm5zU

| # | Speaker | Module | Slides | Time |
|---|---|---|---|---|
| 1 | Oussama Khadraoui | 1 · Data | 1–3 | 3 min |
| 2 | Clément Samson | 2 · Validation and baseline | 4 | 3 min |
| 3 | Richard Kuete | 3 · AutoML v0.1–v0.3 | 5 | 3 min |
| 4 | Adrian Verdes | 4 · v0.4 and final test | 6–9 | 3 min |

Each part is about 200–240 words, which leaves time to show the code. Lines in **[brackets]** say what to show.

The French translation of everything is at the end of this document (Part 2).

---

# Part 1 — English

## Script

### 1 · Oussama — Data (slides 1–3)

**[Slide 1]** Good morning. We're Oussama, Clément, Richard and Adrian, group 1.

**[Slide 2]** Our question: when someone asks for a loan, can we rank how risky it is, using only what the lender knows that day? Lending Club already grades every loan, so beating chance isn't enough. We wanted to beat that grade, on loans issued after the ones we trained on. And it's a ranking for an underwriter, not a yes-or-no: the data has no cost of a default, so there's no honest cut-off.

**[Slide 3]** I'm Oussama, and I handled the data. From 2.26 million rows, we keep 36-month individual loans with a final outcome, issued from 2012 to 2015: the last ones that had finished by the 2018 snapshot. That's 589,249 loans, 14% of which default. And the default rate moves over time, which is why we split by date.

**[Code: `src/data/cohort.py` → `build_cohort`]** Each filter is one step, and the rows it removes are recorded, so this funnel comes from the code.

**[Code: `src/features/engineering.py` → `select_feature_columns`]** The main risk is leakage: columns filled in after the loan starts, like payments received. So only fields documented as known at application enter the main set: income, home ownership, loan purpose and the FICO range. The AI's first selector let 77 unverified fields through; I replaced it with this allowlist. That's A-5 in our audit.

Clément will now explain how we tested all this honestly.

### 2 · Clément — Validation and baseline (slide 4)

**[Slide 4]** Thanks, Oussama. I'm Clément, and I did the validation protocol and the baseline. Shuffling loans at random would mean training on 2015 to predict 2013. So we split by date: train on 2012 to 2014, validate on early 2015, test on late 2015. Inside training, a normal K-fold would shuffle time again, so I built rolling folds: learn on the past, validate on the next six months, four times.

**[Code: `src/validation/splits.py` → `rolling_origin_folds`]** Twelve months minimum to train, six to validate: that's the picture on the slide.

**[Code: `src/validation/leakage.py` → `assert_temporal_order`]** And the code checks itself: this fails if a validation loan is older than a training loan.

The metric: only 15% of loans default, so a model saying "nobody defaults" gets 86% accuracy and finds nothing. We use average precision, which asks whether the real defaults are at the top of the ranking. Chance equals the default rate.

**[Code: `src/models/baseline.py` → `build_baseline`]** Our baseline, a logistic regression, scores 0.2095 on validation, below the grade at 0.2309. That's our honest starting point.

One AI point: it suggested a permutation test on our four folds. They overlap, so they aren't independent. I refused it: that's A-2.

Richard will show how we tried to beat that baseline.

### 3 · Richard — AutoML (slide 5)

**[Slide 5]** Thanks, Clément. I'm Richard, and I built the AutoML part, versions 0.1 to 0.3. One rule: every model family gets the same budget, thirty trials on Clément's four folds, chosen with Optuna's TPE. Otherwise you measure your tuning effort, not the model.

**[Code: `src/automl/pipeline.py` → `_check_folds`, `cross_validate`]** `_check_folds` refuses a shuffled KFold, and `cross_validate` refits the whole pipeline on every fold.

To call a model better, I compare two models on the same loans, resampled a thousand times: a paired bootstrap. It wins only if the 95% interval of the difference stays above zero in two of three seeds.

The versions: in 0.1, the linear models plateau. Version 0.2 adds bagging, a random forest, and boosting, LightGBM. LightGBM wins and stays our final model. Version 0.3 averages and stacks them: no gain, because they make the same mistakes.

**[Code: `src/models/ensemble.py` → `out_of_fold_predictions`]** Scikit-learn's stacking needs folds that cover every row; ours don't, so I wrote this.

We also checked the course methods: grid search finds the same optimum, and feature selection never helps.

AI point: in A-3, it compared stacking on three windows against the others on four, which flattered stacking. We fixed the comparison.

Adrian will present the last model and the final test.

### 4 · Adrian — v0.4, test and conclusion (slides 6–9)

**[Code: `src/models/deep.py` → `FTTransformer`]** Thanks, Richard. I'm Adrian, module 4. Version 0.4 is an FT-Transformer: each column becomes a vector, and attention lets the columns interact. It's expensive, so each of its thirty trials was made cheaper: 40,000 rows, four epochs, one window. That can only weaken it. The AI's first version didn't match the paper, GELU instead of ReGLU: that's A-4.

**[Code: `scripts/run_final_test.py` → `--confirm`]** The test set, 161,997 loans from late 2015, was scored once, after every choice was frozen.

**[Slide 6]** LightGBM scores 0.2681. Chance is 0.147, and the lender's interest rate scores 0.2529.

**[Slide 7]** On the same loans, LightGBM beats the interest rate by 0.015 and the grade by 0.037, with intervals above zero. So yes, we answer our question. The ensemble ties, and my transformer barely beats the rate: it makes the same mistakes as LightGBM.

**[Slide 8]** Under stress it degrades but doesn't collapse: about 5% for a one-standard-deviation shift, 10% for heavy noise.

**[Slide 9]** Our limits: accepted loans only, no borrower ID, no cost data. Our conclusion: a second opinion next to the lender's pricing. And better features, not bigger models: changing the feature set is worth 0.04, more than any algorithm. Thank you, we're happy to take your questions.

## Questions and answers

**1. Why average precision, not accuracy or ROC-AUC?** *(Clément)*
Accuracy rewards saying "no default" to everyone: 86%, and no default found. ROC-AUC weighs both classes equally, so it can look good while the top of the list is poor. Average precision looks at the defaults at the top, and its chance level is the default rate.

**2. What is a p-value? Did you use one?** *(Clément)*
It's the probability of a result at least this extreme if there were really no difference. We don't report p-values: we use a confidence interval on the paired difference. If it excludes zero, the difference is detectable.

**3. What is cross-validation leakage? How do you avoid it?** *(Oussama)*
It's when information from the evaluated rows reaches training, for example fitting the scaler on all the data before splitting. Our preprocessing is inside a pipeline refitted on each fold, and the folds refuse shuffled splitters.

**4. The lender wants to catch 80% of defaults. What changes?** *(Clément)*
That's the precision–recall trade-off: a lower threshold catches more defaults but flags more good borrowers. Where to stop depends on the cost of each error, which we don't have, so we don't pick a threshold.

**5. What if all incomes rise, say with inflation?** *(Adrian)*
That's covariate shift. If every income rises by the same amount, a linear model keeps the same order. Trees have fixed split points, so loans cross them. We measured it: a one-standard-deviation shift costs LightGBM 5.4%.

**6. Someone declares an income of ten million?** *(Oussama)*
We don't clip values: clipping limits computed on all the data would leak. The median imputer isn't affected, and for LightGBM the value just falls on one side of a split. In production we'd add input range checks.

**7. A loan purpose appears that training never saw?** *(Oussama)*
The encoder ignores unknown categories: the loan is treated like the reference category, silently. It doesn't crash, but nothing counts these cases yet.

**8. Why no SMOTE or class weights?** *(Clément)*
The imbalance is moderate, and these methods mainly shift the probabilities, while average precision looks at every threshold. We excluded them by reasoning, not by testing. If used, SMOTE must sit inside the training-fold pipeline.

**9. Are your "extended" features all known at origination?** *(Oussama, Richard)*
Not all are confirmed: some, like employment length, have no confirmed timing in the dictionary. That's why we report both sets. On the strictly verified set, every model stays around 0.21 and loses to the grade.

**10. LightGBM overfits more than the logistic regression. Why keep it?** *(Richard)*
Its train-to-validation gap in lift is 0.26 against 0.045. But it still wins on validation and on test, with intervals above zero: its extra capacity buys more signal than it loses.

**11. Why didn't the ensemble help?** *(Richard)*
Averaging helps when models make different errors. Ours rank loans almost the same way, so there is little to cancel.

**12. Why TPE and not grid search?** *(Richard)*
A grid grows with the number of settings: for LightGBM, 1,024 configurations against our 30 trials, so the budgets wouldn't be equal. We checked anyway: the grid finds the same optimum.

**13. You scored the test for every version. Isn't that peeking?** *(Adrian)*
The final model was fixed on validation before the test run, and nothing changed afterwards. The other scores are descriptive. We recorded it as a deviation from our protocol.

**14. Is the bootstrap valid if loans aren't independent?** *(Richard)*
Not fully: loans from the same month share the economy, so the intervals may be too narrow. That's why we add three seeds and month-by-month results.

**15. Could a borrower be in both training and test?** *(Clément)*
We can't check directly: there's no borrower ID. A proxy finds 738 to 3,916 groups crossing the split. So we declare this risk; we can't control it.

**16. What did the AI do, and what did you do?** *(each speaker)*
Each of us caught at least one AI error in our module: A-5 for Oussama, A-2 for Clément, A-3 for Richard, A-4 for Adrian. The design decisions, like the date split, the equal budget and the decision rule, are ours.

---

# Part 2 — Version française

## Script (traduction)

### 1 · Oussama — Données (diapos 1 à 3)

**[Diapo 1]** Bonjour. Nous sommes Oussama, Clément, Richard et Adrian, le groupe 1.

**[Diapo 2]** Notre question : quand quelqu'un demande un prêt, peut-on classer son niveau de risque avec seulement ce que le prêteur sait ce jour-là ? Lending Club note déjà chaque prêt, donc battre le hasard ne suffit pas. On voulait battre cette note, sur des prêts émis après ceux de l'entraînement. Et c'est un classement pour un analyste crédit, pas un oui ou non : les données n'ont pas le coût d'un défaut, donc pas de seuil honnête.

**[Diapo 3]** Je suis Oussama, je me suis occupé des données. Sur 2,26 millions de lignes, on garde les prêts individuels sur 36 mois dont l'issue est connue, émis de 2012 à 2015 : les derniers terminés à la date de l'extraction, fin 2018. Cela donne 589 249 prêts, dont 14 % font défaut. Et le taux de défaut bouge dans le temps : c'est pour ça qu'on découpe par date.

**[Code : `build_cohort`]** Chaque filtre est une étape, et les lignes retirées sont enregistrées : cet entonnoir vient du code.

**[Code : `select_feature_columns`]** Le risque principal, c'est la fuite de données : des colonnes remplies après le début du prêt, comme les paiements reçus. Seuls les champs documentés comme connus à la demande entrent dans l'ensemble principal : revenu, logement, objet du prêt et fourchette FICO. Le premier sélecteur écrit par l'IA laissait passer 77 champs non vérifiés ; je l'ai remplacé par cette liste autorisée. C'est A-5 dans notre audit.

Clément va maintenant expliquer comment on a testé tout ça honnêtement.

### 2 · Clément — Validation et baseline (diapo 4)

**[Diapo 4]** Merci Oussama. Je suis Clément, j'ai fait le protocole de validation et le modèle de référence. Mélanger les prêts au hasard reviendrait à s'entraîner sur 2015 pour prédire 2013. On découpe donc par date : entraînement 2012–2014, validation début 2015, test fin 2015. Dans l'entraînement, un K-fold classique mélangerait encore le temps, donc j'ai construit des plis glissants : apprendre sur le passé, valider sur les six mois suivants, quatre fois.

**[Code : `rolling_origin_folds`]** Douze mois minimum pour entraîner, six pour valider : c'est le schéma de la diapo.

**[Code : `assert_temporal_order`]** Et le code se vérifie lui-même : il échoue si un prêt de validation est plus ancien qu'un prêt d'entraînement.

La métrique : seuls 15 % des prêts font défaut, donc un modèle qui dit « personne ne fait défaut » a 86 % d'accuracy et ne trouve rien. On utilise l'average precision, qui regarde si les vrais défauts sont en haut du classement. Le hasard vaut le taux de défaut.

**[Code : `build_baseline`]** Notre modèle de référence, une régression logistique, obtient 0,2095 en validation, sous le grade à 0,2309. C'est notre point de départ honnête.

Côté IA : elle proposait un test de permutation sur nos quatre plis. Ils se chevauchent, donc ne sont pas indépendants. Je l'ai refusé : c'est A-2.

Richard va montrer comment on a essayé de battre ce modèle.

### 3 · Richard — AutoML (diapo 5)

**[Diapo 5]** Merci Clément. Je suis Richard, j'ai construit la partie AutoML, versions 0.1 à 0.3. Une règle : chaque famille de modèles a le même budget, trente essais sur les quatre plis de Clément, choisis avec TPE d'Optuna. Sinon on mesure son effort de réglage, pas le modèle.

**[Code : `_check_folds`, `cross_validate`]** `_check_folds` refuse un KFold mélangé, et `cross_validate` réapprend tout le pipeline à chaque pli.

Pour dire qu'un modèle est meilleur, je compare deux modèles sur les mêmes prêts, rééchantillonnés mille fois : un bootstrap apparié. Il gagne seulement si l'intervalle à 95 % de la différence reste au-dessus de zéro dans deux graines sur trois.

Les versions : en 0.1, les modèles linéaires plafonnent. La 0.2 ajoute le bagging, une forêt aléatoire, et le boosting, LightGBM. LightGBM gagne et reste notre modèle final. La 0.3 les moyenne et les empile : aucun gain, car ils font les mêmes erreurs.

**[Code : `out_of_fold_predictions`]** Le stacking de scikit-learn exige des plis qui couvrent toutes les lignes ; les nôtres non, donc j'ai écrit cette fonction.

On a aussi vérifié les méthodes du cours : la grid search trouve le même optimum, et la sélection de variables n'aide jamais.

Côté IA : dans A-3, elle comparait le stacking sur trois fenêtres aux autres modèles sur quatre, ce qui l'avantageait. On a corrigé la comparaison.

Adrian va présenter le dernier modèle et le test final.

### 4 · Adrian — v0.4, test et conclusion (diapos 6 à 9)

**[Code : `FTTransformer`]** Merci Richard. Je suis Adrian, module 4. La version 0.4 est un FT-Transformer : chaque colonne devient un vecteur, et l'attention fait interagir les colonnes. Il coûte cher, donc chacun de ses trente essais a été allégé : 40 000 lignes, quatre époques, une fenêtre. Ça ne peut que l'affaiblir. La première version de l'IA ne correspondait pas à l'article, GELU au lieu de ReGLU : c'est A-4.

**[Code : `--confirm`]** L'ensemble de test, 161 997 prêts de fin 2015, n'a été noté qu'une fois, après que tous les choix ont été figés.

**[Diapo 6]** LightGBM obtient 0,2681. Le hasard vaut 0,147, et le taux d'intérêt du prêteur 0,2529.

**[Diapo 7]** Sur les mêmes prêts, LightGBM bat le taux d'intérêt de 0,015 et le grade de 0,037, avec des intervalles au-dessus de zéro. Donc oui, on répond à notre question. L'ensemble fait jeu égal, et mon transformer bat tout juste le taux : il fait les mêmes erreurs que LightGBM.

**[Diapo 8]** Sous contrainte, il se dégrade sans s'effondrer : environ 5 % pour un décalage d'un écart-type, 10 % pour un bruit fort.

**[Diapo 9]** Nos limites : seulement des prêts acceptés, pas d'identifiant d'emprunteur, pas de données de coût. Notre conclusion : un second avis à côté de la tarification du prêteur. Et de meilleures variables plutôt que de plus gros modèles : changer d'ensemble de variables vaut 0,04, plus que n'importe quel algorithme. Merci, nous sommes prêts pour vos questions.

## Questions-réponses (traduction et pièges)

1. **Pourquoi l'average precision ?** L'accuracy récompense « aucun défaut » pour tous (86 %, aucun défaut trouvé). La ROC-AUC pèse les deux classes de façon égale. L'average precision regarde les défauts en haut de liste, et son niveau de hasard est le taux de défaut.
   *Piège :* le niveau de hasard change selon le bloc (0,1512 en validation, 0,1470 en test) ; on ne compare pas une AP brute d'un bloc à l'autre.
2. **La p-value ?** C'est la probabilité d'un résultat au moins aussi extrême s'il n'y avait vraiment aucune différence. On utilise plutôt un intervalle de confiance sur la différence appariée.
   *Piège :* ne jamais dire « la probabilité que l'hypothèse soit vraie ».
3. **Fuite en validation croisée ?** C'est quand l'information des lignes évaluées atteint l'entraînement, par exemple un scaler ajusté sur toutes les données. Chez nous, le pipeline est réappris à chaque pli.
   *Piège :* c'est la pénalité la plus lourde (note plafonnée à 10/20) ; citez le `clone` de `cross_validate`.
4. **Attraper 80 % des défauts ?** C'est le compromis précision–rappel. Sans coût des erreurs, on ne choisit pas de seuil.
   *Piège :* n'inventez pas de chiffre de précision.
5. **Les revenus augmentent ?** Un décalage identique pour tous ne change pas l'ordre d'un modèle linéaire ; les arbres, eux, sont touchés. On a mesuré −5,4 % pour un écart-type.
   *Piège :* une hausse en pourcentage change l'ordre, même pour un modèle linéaire.
6. **Un revenu de dix millions ?** On n'écrête pas, la médiane n'est pas touchée, et l'arbre range la valeur d'un côté d'une coupure.
   *Piège :* le rapport dit qu'aucune valeur n'a été écrêtée.
7. **Une catégorie inconnue ?** Elle est traitée comme la catégorie de référence, sans erreur et sans compteur.
8. **SMOTE ou pondération ?** Exclus par raisonnement, pas testés ; SMOTE irait dans le pipeline du pli.
   *Piège :* ne dites jamais « on a testé ».
9. **Les variables « extended » sont-elles connues à l'octroi ?** Pas toutes de façon confirmée (par exemple l'ancienneté dans l'emploi). Sur l'ensemble vérifié, tout reste vers 0,21 et perd contre le grade.
   *Piège :* c'est le point le plus fragile ; reconnaissez-le franchement.
10. **LightGBM surapprend ?** Son écart de lift est de 0,26 contre 0,045, mais il gagne quand même en validation et en test.
11. **Pourquoi l'ensemble n'aide pas ?** Les modèles font les mêmes erreurs.
12. **Pourquoi TPE ?** Une grille grossit avec le nombre de réglages (1 024 configurations pour LightGBM) ; la vérification par grille donne le même optimum.
13. **Test noté pour chaque version ?** Le modèle final était figé avant ; c'est un écart au protocole, consigné dans doc 07.
    *Piège :* ne cachez pas cet écart, assumez-le.
14. **Bootstrap et indépendance ?** Pas totalement valide ; c'est pourquoi on ajoute trois graines et les résultats mois par mois.
15. **Même emprunteur des deux côtés ?** Pas d'identifiant ; un indicateur approché trouve 738 à 3 916 groupes ; le risque est déclaré, pas contrôlé.
16. **L'IA et vous ?** Chacun cite son entrée d'audit sans notes : A-5 (Oussama), A-2 (Clément), A-3 (Richard), A-4 (Adrian).

## Conseils

**Chiffres à connaître :**
- 589 249 prêts, 14 % de défauts ;
- 86 % d'accuracy pour « personne ne fait défaut » ;
- baseline 0,2095 contre 0,2309 pour le grade (validation) ;
- LightGBM 0,2681 sur le test, hasard 0,147, taux d'intérêt 0,2529 ;
- gains : +0,015 contre le taux, +0,037 contre le grade.

**Démonstration de code :** ouvrez vos fichiers à l'avance, un onglet chacun, avec la police agrandie (Ctrl et +). Pointez la ligne, ne lisez pas le code.

**Forme :**
- Retenez vos idées et vos chiffres, pas les phrases mot pour mot.
- Dites « I » pour votre module et « we » pour les décisions de groupe.
- Répétez deux fois avec un chronomètre, en changeant vraiment d'écran entre deux personnes.
- Si vous ne savez pas, dites ce qui a été mesuré et ce qui ne l'a pas été.
