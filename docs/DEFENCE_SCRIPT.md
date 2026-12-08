# Script de soutenance · Groupe 1 · ML-2026

4 interventions de 3 minutes, puis les questions du professeur. Le texte à prononcer est en anglais, car la présentation doit se faire en anglais. La traduction française, en citation, sert à comprendre chaque phrase et à se l'approprier. Les lignes **[Diapo]** et **[Code]** indiquent quoi montrer : une diapositive du deck ou un fichier du dépôt.

Deck : https://claude.ai/artifact/Nx5k6XsKwPuszVAvCkm5zU

---

## A. Déroulement général

L'ordre suit le chemin des données : d'où elles viennent, comment on évalue, quels modèles, quel résultat. Chacun présente le module qu'il a réellement écrit (`ai_governance/CONTRIBUTIONS.md`). C'est ce que note le critère « Code Ownership » de la soutenance individuelle.

| Ordre | Intervenant | Module | Diapos | Durée | Objectif |
|---|---|---|---|---|---|
| 1 | Oussama | 1 · Données | 1–3 | 3 min | Poser la question, présenter les données et le contrôle des colonnes connues à l'octroi |
| 2 | Clément | 2 · Validation et baseline | 4–5 | 3 min | Expliquer le découpage dans le temps, les garde-fous anti-fuite, la métrique et la baseline |
| 3 | Richard | 3 · AutoML v0.1–v0.3 | 6–8 | 3 min | Expliquer le protocole de comparaison, les trois versions et les vérifications du cours |
| 4 | Adrian | 4 · v0.4 et test final | 9–13 | 3 min | Présenter le modèle hors cours, le résultat sur le test, les limites et la conclusion |
| — | Tous | — | 14 | reste | Questions : chacun répond d'abord sur son module (section D) |

Chaque partie fait 340 à 420 mots, soit environ 3 minutes à un rythme calme. Chronométrez une répétition. Si quelqu'un dépasse, coupez dans ses phrases sur le code, pas dans le résultat.

---

## B. Script oral complet

### 1 · Oussama Khadraoui — Module 1 · diapos 1 à 3 · 3 min

**À faire passer :**
- La question et la barre à franchir : le grade du prêteur, pas le hasard.
- Pourquoi 589 249 prêts, et pourquoi 2012–2015.
- Les colonnes « connues le jour de la demande », et l'erreur de l'IA rattrapée (A-5).

**[Diapo 1 · titre]**

Good morning. We are Oussama, Clément, Richard and Adrian, group 1. Our project starts from a question lenders ask every day: when someone applies for a loan, how likely is it that they won't pay it back?

> Bonjour. Nous sommes Oussama, Clément, Richard et Adrian, le groupe 1. Notre projet part d'une question que les prêteurs se posent tous les jours : quand quelqu'un demande un prêt, quelle est la probabilité qu'il ne le rembourse pas ?

**[Diapo 2 · la question]**

We used real data from Lending Club, an American peer-to-peer lending platform. Our goal is to rank 36-month loans by their risk of default, using only what the lender knows on the day of the application. And the bar is high. Beating chance is easy. We wanted to beat Lending Club's own grade, on loans issued after the ones we learned from.

> Nous avons utilisé de vraies données de Lending Club, une plateforme américaine de prêt entre particuliers. Notre objectif : classer les prêts sur 36 mois selon leur risque de défaut, en n'utilisant que ce que le prêteur sait le jour de la demande. Et la barre est haute. Battre le hasard, c'est facile. Nous voulions battre la note que Lending Club donne lui-même, sur des prêts émis après ceux sur lesquels on a appris.

We build a ranking to help a human underwriter, not a machine that says yes or no. The data says nothing about what a default really costs, so we can't honestly choose a cut-off.

> On construit un classement pour aider un analyste crédit, pas une machine qui dit oui ou non. Les données ne disent rien de ce que coûte vraiment un défaut, donc on ne peut pas choisir honnêtement un seuil.

**[Diapo 3 · données]**

I'm Oussama, and I was in charge of the data, module 1. The raw file has 2.26 million rows and 151 columns. We kept 36-month loans, individual applications, and loans with a final outcome: fully paid or charged off. Then only loans issued from 2012 to 2015. Why stop there? The snapshot was taken at the end of 2018, so a 36-month loan from 2017 isn't finished yet. That leaves 589,249 loans, and 14% of them default.

> Je suis Oussama, je me suis occupé des données, le module 1. Le fichier brut fait 2,26 millions de lignes et 151 colonnes. On a gardé les prêts sur 36 mois, les demandes individuelles, et les prêts dont l'issue est connue : remboursé ou passé en perte. Puis seulement les prêts émis de 2012 à 2015. Pourquoi s'arrêter là ? L'extraction date de fin 2018, donc un prêt de 36 mois émis en 2017 n'est pas encore terminé. Il reste 589 249 prêts, dont 14 % font défaut.

**[Code · `src/data/cohort.py` → `build_cohort`]**

In build_cohort, each filter is one step, and the rows it removes are recorded. So the funnel on the slide comes from the code, not from numbers typed by hand.

> Dans build_cohort, chaque filtre est une étape, et le nombre de lignes qu'il retire est enregistré. L'entonnoir de la diapo vient donc du code, pas de chiffres tapés à la main.

The hardest part was the columns. Many look useful but are filled in after the loan starts: payments, recoveries, updated credit scores. Using them means predicting with information from the future. That's data leakage. So I checked every column against Lending Club's official data dictionary.

> Le plus difficile, c'était les colonnes. Beaucoup ont l'air utiles mais sont remplies après le début du prêt : paiements, recouvrements, scores de crédit mis à jour. Les utiliser revient à prédire avec des informations du futur. C'est ce qu'on appelle une fuite de données. J'ai donc vérifié chaque colonne dans le dictionnaire officiel de Lending Club.

**[Code · `src/features/engineering.py` → `select_feature_columns`]**

Only fields documented as known at application time enter the main set: income, home ownership, loan purpose, and the FICO credit-score range.

> Seuls les champs documentés comme connus au moment de la demande entrent dans l'ensemble principal : le revenu, le statut de logement, l'objet du prêt et la fourchette du score de crédit FICO.

This is where the AI assistant went wrong. Its first selector let 105 features through, 77 of them unverified. I replaced it with this allowlist: that's entry A-5 in our audit. And in A-1, pandas guessed the type of the loan ID differently from one chunk to the next, so now the ID is always read as text.

> C'est là que l'assistant IA s'est trompé. Son premier sélecteur laissait passer 105 variables, dont 77 non vérifiées. Je l'ai remplacé par cette liste autorisée : c'est l'entrée A-5 de notre audit. Et dans A-1, pandas devinait le type de l'identifiant différemment d'un morceau du fichier à l'autre, donc l'identifiant est maintenant toujours lu comme du texte.

Last point: everything that learns from the data, like the median imputer or the scaler, sits inside a pipeline, so it only ever learns from training rows.

> Dernier point : tout ce qui apprend des données, comme l'imputation par la médiane ou la normalisation, est dans un pipeline, donc n'apprend que sur les lignes d'entraînement.

---

### 2 · Clément Samson — Module 2 · diapos 4 et 5 · 3 min

**À faire passer :**
- Pourquoi un découpage dans le temps, et le principe des plis glissants.
- Pourquoi l'accuracy ne marche pas, et ce que mesure l'average precision.
- La baseline perd contre le grade : c'est le point de départ honnête.

**[Diapo 4 · contrôle des fuites]**

Thanks, Oussama. I'm Clément, and I handled module 2: the validation protocol and the baseline.

> Merci Oussama. Je suis Clément, je me suis occupé du module 2 : le protocole de validation et le modèle de référence.

Our loans are ordered in time, and the default rate moves: 13.25% in our training years, 15.12% in early 2015. If we shuffled the loans at random, the model would train on 2015 and be tested on 2013. It would learn from the future. So we split by date: we train on 2012 to 2014, validate on the first half of 2015, and keep the second half of 2015 as the test set.

> Nos prêts sont ordonnés dans le temps, et le taux de défaut bouge : 13,25 % sur nos années d'entraînement, 15,12 % début 2015. Si on mélangeait les prêts au hasard, le modèle s'entraînerait sur 2015 et serait testé sur 2013. Il apprendrait du futur. Donc on découpe par date : entraînement de 2012 à 2014, validation sur le premier semestre 2015, et le second semestre 2015 est gardé comme ensemble de test.

**[Code · `src/validation/splits.py` → `rolling_origin_folds`]**

To tune models we also need validation inside the training years, and a normal K-fold would shuffle time again. So I built rolling-origin folds: train on twelve months, validate on the next six. Then train on eighteen, validate on the next six, and so on. Four folds, from early 2013 to late 2014. It mirrors real use: learn from the past, predict the next six months.

> Pour régler les modèles, il faut aussi une validation à l'intérieur des années d'entraînement, et un K-fold classique mélangerait encore le temps. J'ai donc construit des plis glissants : on entraîne sur douze mois, on valide sur les six suivants. Puis on entraîne sur dix-huit, on valide sur les six suivants, et ainsi de suite. Quatre plis, de début 2013 à fin 2014. Ça imite l'usage réel : apprendre du passé, prédire les six mois suivants.

**[Code · `src/validation/leakage.py`]**

And we don't rely on being careful. assert_no_leaky_columns rejects post-origination columns, and assert_temporal_order fails if a validation loan is older than a training loan. Both have tests.

> Et on ne compte pas seulement sur notre vigilance. assert_no_leaky_columns refuse les colonnes postérieures à l'octroi, et assert_temporal_order échoue si un prêt de validation est plus ancien qu'un prêt d'entraînement. Les deux sont testés.

**[Diapo 5 · métrique]**

How do we measure success? About 15% of loans default. A model that says "nobody defaults" gets 86% accuracy and finds zero defaults. So we use average precision: it checks whether the real defaults sit at the top of the ranking. A random ranking scores the default rate itself, about 0.15 on validation. That's our floor.

> Comment mesurer le succès ? Environ 15 % des prêts font défaut. Un modèle qui dit « personne ne fait défaut » obtient 86 % d'accuracy et ne trouve aucun défaut. On utilise donc l'average precision : elle vérifie si les vrais défauts sont en haut du classement. Un classement au hasard obtient le taux de défaut lui-même, environ 0,15 en validation. C'est notre plancher.

**[Code · `src/models/baseline.py` → `build_baseline`]**

Our baseline is a plain logistic regression on Oussama's features. On validation it scores 0.2095. Better than chance, but below Lending Club's grade, at 0.2309. So with those features alone, the lender already knew more than we did.

> Notre modèle de référence est une simple régression logistique sur les variables d'Oussama. En validation, il obtient 0,2095. Mieux que le hasard, mais en dessous du grade de Lending Club, à 0,2309. Avec ces seules variables, le prêteur en savait déjà plus que nous.

On AI: the assistant suggested a permutation test on our four fold scores, to get a p-value. But our folds overlap and drift in time, so they aren't independent, and the test's main assumption fails. I rejected it, that's entry A-2. We compare models with a paired bootstrap instead, and Richard will explain how.

> Côté IA : l'assistant proposait un test de permutation sur les scores de nos quatre plis, pour obtenir une p-value. Mais nos plis se chevauchent et dérivent dans le temps : ils ne sont pas indépendants, donc l'hypothèse principale du test tombe. Je l'ai refusé, c'est l'entrée A-2. On compare plutôt les modèles avec un bootstrap apparié, que Richard va expliquer.

---

### 3 · Richard Kuete — Module 3 · diapos 6 à 8 · 3 min

**À faire passer :**
- Le même budget pour tous les modèles, et la règle de décision par bootstrap apparié.
- v0.1 plafonne, v0.2 gagne avec LightGBM, v0.3 n'apporte rien, et pourquoi.
- Les techniques du cours (grid search, sélection de variables), vérifiées sur notre protocole.

**[Diapo 6 · protocole]**

Thanks, Clément. I'm Richard, and I built the AutoML pipeline, versions 0.1 to 0.3.

> Merci Clément. Je suis Richard, j'ai construit le pipeline AutoML, les versions 0.1 à 0.3.

My first rule: every model family gets the same search budget. Thirty trials, each scored on Clément's four folds. Give the new model more tuning than the old one, and you measure your own effort, not the model. To pick the trials, I used Optuna's TPE: it looks at earlier trials and tries values near the good ones, instead of walking through a fixed grid.

> Ma première règle : chaque famille de modèles a le même budget de recherche. Trente essais, chacun noté sur les quatre plis de Clément. Si on règle plus le nouveau modèle que l'ancien, on mesure son propre effort, pas le modèle. Pour choisir les essais, j'ai utilisé TPE d'Optuna : il regarde les essais précédents et teste des valeurs proches des bonnes, au lieu de parcourir une grille fixe.

**[Code · `src/automl/pipeline.py` → `_check_folds`, `cross_validate`]**

_check_folds refuses a KFold object outright, so nobody can shuffle time by accident. And cross_validate clones the whole pipeline for every fold, so the imputer and the scaler are refitted each time.

> _check_folds refuse directement un objet KFold, donc personne ne peut mélanger le temps par accident. Et cross_validate clone tout le pipeline à chaque pli, donc l'imputation et la normalisation sont réapprises à chaque fois.

Then, how do we say a model is better? Not because its number is higher. I resample the validation loans a thousand times and compute the difference between two models on the same loans each time. That's a paired bootstrap. A model wins only if the 95% interval of that difference stays above zero, in at least two of our three random seeds.

> Ensuite, comment dire qu'un modèle est meilleur ? Pas parce que son chiffre est plus haut. Je rééchantillonne les prêts de validation mille fois et je calcule à chaque fois la différence entre deux modèles sur les mêmes prêts. C'est un bootstrap apparié. Un modèle gagne seulement si l'intervalle à 95 % de cette différence reste au-dessus de zéro, dans au moins deux de nos trois graines aléatoires.

**[Diapo 7 · versions]**

Version 0.1: logistic regression, a decision tree and a linear SVM. The linear models hit a ceiling: almost all thirty trials land within 0.001 of the best. Version 0.2 adds a random forest, which is bagging: many trees on random samples, averaged. And LightGBM, which is boosting: each new tree corrects the errors of the previous ones. LightGBM wins, and it is still our final model. Version 0.3 combines models, with a simple average and with stacking. It doesn't help, because the models get the same loans wrong.

> Version 0.1 : régression logistique, arbre de décision et SVM linéaire. Les modèles linéaires plafonnent : presque tous les trente essais finissent à moins de 0,001 du meilleur. La version 0.2 ajoute une forêt aléatoire, c'est du bagging : beaucoup d'arbres sur des échantillons aléatoires, moyennés. Et LightGBM, c'est du boosting : chaque nouvel arbre corrige les erreurs des précédents. LightGBM gagne, et c'est toujours notre modèle final. La version 0.3 combine les modèles, par une simple moyenne et par stacking. Ça n'aide pas, parce que les modèles se trompent sur les mêmes prêts.

**[Code · `src/models/ensemble.py` → `out_of_fold_predictions`]**

Scikit-learn's stacking needs folds that cover every row. Ours don't, so I wrote out_of_fold_predictions, which uses only the four separate validation windows.

> Le stacking de scikit-learn exige des plis qui couvrent toutes les lignes. Les nôtres non, donc j'ai écrit out_of_fold_predictions, qui n'utilise que les quatre fenêtres de validation séparées.

**[Diapo 8 · vérifications]**

We also ran the course techniques as checks. An exhaustive grid search finds the same optimum as TPE, and filter, wrapper or L1 feature selection never beats keeping every column.

> On a aussi appliqué les techniques du cours comme vérifications. Une grid search exhaustive trouve le même optimum que TPE, et la sélection de variables, par filtre, wrapper ou L1, ne fait jamais mieux que de garder toutes les colonnes.

The AI wrote a lot of code with me, but I checked each decision. In A-3, it compared stacking on three windows with the other models on four. The skipped window scores lower than the others, so stacking looked better than it was. We now compare on the same windows.

> L'IA a écrit beaucoup de code avec moi, mais j'ai vérifié chaque décision. Dans A-3, elle comparait le stacking sur trois fenêtres et les autres modèles sur quatre. La fenêtre ignorée a un score plus bas que les autres, donc le stacking paraissait meilleur qu'il ne l'était. On compare maintenant sur les mêmes fenêtres.

---

### 4 · Adrian Verdes — Module 4 · diapos 9 à 13 · 3 min

**À faire passer :**
- Ce qu'est un FT-Transformer, et pourquoi sa recherche est plus faible ; le reconnaître.
- Le résultat sur le test, avec son intervalle : oui, on bat le taux d'intérêt.
- Les limites et la conclusion : de meilleures variables plutôt que de plus gros modèles.

**[Diapo 7 (carte v0.4) ou Code · `src/models/deep.py` → `FeatureTokenizer`, `FTTransformer`]**

Thanks, Richard. I'm Adrian, and I did module 4: the out-of-course model, the evaluation code, and the final test.

> Merci Richard. Je suis Adrian, je me suis occupé du module 4 : le modèle hors cours, le code d'évaluation et le test final.

Version 0.4 is an FT-Transformer, a deep-learning model for tables. Each column becomes a small vector, a token, and attention lets every token look at all the others, so the model can learn how features interact. We chose it to make different mistakes from the trees.

> La version 0.4 est un FT-Transformer, un modèle d'apprentissage profond pour les tableaux. Chaque colonne devient un petit vecteur, un token, et le mécanisme d'attention permet à chaque token de regarder tous les autres, pour apprendre comment les variables interagissent. On l'a choisi pour qu'il fasse des erreurs différentes de celles des arbres.

It's expensive: about four minutes per epoch on the full training set, on CPU. So I kept the same thirty trials but made each one cheaper: 40,000 rows, at most four epochs, one window. That can only weaken its search. Early stopping uses the last six months of the training years, never validation. And the AI's first version looked right but didn't match the paper: GELU instead of ReGLU, among other textbook defaults. That's A-4, and we corrected it against the paper.

> Il coûte cher : environ quatre minutes par époque sur tout l'ensemble d'entraînement, sur processeur. J'ai donc gardé les trente essais, mais chacun est moins coûteux : 40 000 lignes, quatre époques au plus, une seule fenêtre. Ça ne peut qu'affaiblir sa recherche. L'arrêt anticipé utilise les six derniers mois des années d'entraînement, jamais la validation. Et la première version écrite par l'IA avait l'air juste mais ne correspondait pas à l'article : GELU au lieu de ReGLU, entre autres choix par défaut des manuels. C'est A-4, et on l'a corrigée en suivant l'article.

**[Diapo 9 · résultats, puis Code · `scripts/run_final_test.py` → `--confirm`]**

Then the test set: 161,997 loans from the second half of 2015, scored once, after every choice was frozen. The script refuses to run without the confirm flag. LightGBM scores 0.2681. Chance is 0.147, and Lending Club's interest rate scores 0.2529.

> Ensuite l'ensemble de test : 161 997 prêts du second semestre 2015, notés une seule fois, après que tous les choix ont été figés. Le script refuse de tourner sans l'option confirm. LightGBM obtient 0,2681. Le hasard donne 0,147, et le taux d'intérêt de Lending Club 0,2529.

**[Diapo 10 · différences appariées]**

Against the interest rate, the paired difference is plus 0.015, and the whole 95% interval is above zero. Against the grade, plus 0.037. So the answer to our question is yes. The ensemble ties with LightGBM. My transformer only just beats the interest rate, and it doesn't make different mistakes: it shares 75% of its riskiest loans with LightGBM. That idea was refuted, and we report it.

> Face au taux d'intérêt, la différence appariée est de plus 0,015, et tout l'intervalle à 95 % est au-dessus de zéro. Face au grade, plus 0,037. Donc la réponse à notre question est oui. L'ensemble fait jeu égal avec LightGBM. Mon transformer bat tout juste le taux d'intérêt, et il ne fait pas des erreurs différentes : il partage 75 % de ses prêts les plus risqués avec LightGBM. Cette idée est réfutée, et on le dit.

**[Diapo 11 · modes d'échec]**

Under stress, shifting every input by one standard deviation costs about 5%, and heavy noise about 10%. It degrades, it doesn't collapse.

> Sous contrainte, décaler toutes les entrées d'un écart-type coûte environ 5 %, et un bruit fort environ 10 %. Le modèle se dégrade, il ne s'effondre pas.

**[Diapo 13 · conclusion — la 12 peut rester affichée pendant les limites]**

Our limits: accepted loans only, no borrower ID, and no cost data. Our conclusion: use it as a second opinion next to the lender's pricing. And to go further, get better features, not bigger models: switching feature sets is worth 0.04, more than any algorithm. Thank you. We're happy to take your questions.

> Nos limites : seulement des prêts acceptés, pas d'identifiant d'emprunteur, pas de données de coût. Notre conclusion : l'utiliser comme un second avis à côté de la tarification du prêteur. Et pour aller plus loin, il faut de meilleures variables, pas de plus gros modèles : changer d'ensemble de variables vaut 0,04, plus que n'importe quel algorithme. Merci. Nous sommes prêts pour vos questions.

---

## C. Transitions

Chaque passage de parole nomme la personne suivante et annonce sa partie en une phrase. La personne qui reprend commence par « Thanks » puis se présente : c'est déjà dans le script.

**Oussama → Clément**
"So the data is clean and every column is known at application time. Clément will now explain how we split it in time, and how we kept the test set untouched."
> « Les données sont propres et chaque colonne est connue au moment de la demande. Clément va maintenant expliquer comment on les a découpées dans le temps, et comment on a gardé l'ensemble de test intact. »

**Clément → Richard**
"So we know how to measure, and we know the bar. Richard will show how we searched for better models, and how we decided that one beats another."
> « On sait comment mesurer, et on connaît la barre. Richard va montrer comment on a cherché de meilleurs modèles, et comment on a décidé qu'un modèle en bat un autre. »

**Richard → Adrian**
"That leaves one idea we hadn't tried: a model from outside the course. Adrian built it, and he also ran the final test."
> « Il restait une idée qu'on n'avait pas testée : un modèle hors du cours. C'est Adrian qui l'a construit, et c'est aussi lui qui a lancé le test final. »

**Adrian → questions**
"Thank you. We're happy to take your questions; each of us can go into the code of our own module."
> « Merci. Nous sommes prêts pour vos questions ; chacun peut entrer dans le code de son propre module. »

---

## D. Questions-réponses

La note individuelle compte 3 points de « rigueur statistique », évalués par des questions « et si… ». Le nom indique qui répond en premier ; les autres complètent seulement si besoin. Les réponses sont à dire en anglais. La ligne **À surveiller** signale le piège.

**1. Why average precision, and not accuracy or ROC-AUC?** — *Clément (Richard en appui)*
Accuracy rewards saying "no default" to everyone: 86%, and zero defaults found. ROC-AUC weighs both classes equally, so with 15% defaults it can look good while the top of the list is poor. Average precision summarises precision across every recall level, and its chance level is the default rate, so we always know the floor.
> **À surveiller :** le niveau de hasard change selon le bloc (0,1512 en validation, 0,1470 en test). On ne compare jamais une AP brute d'un bloc à l'autre : c'est pour ça que le rapport parle de « lift ».

**2. What is a p-value? Did you use one?** — *Clément*
A p-value is the probability of seeing a result at least as extreme as ours if there were really no difference. We don't report p-values. We use a confidence interval on the paired difference: if the 95% interval excludes zero, the difference is detectable. We refused a permutation test on fold scores, because our folds overlap and drift, so they aren't exchangeable.
> **À surveiller :** ne jamais dire « la probabilité que l'hypothèse soit vraie ». Et « pas de différence détectable » ne veut pas dire « égalité prouvée ».

**3. What is cross-validation leakage, and how do you prevent it?** — *Oussama (Richard en appui)*
It's when information from the rows you evaluate on reaches training: for example fitting the scaler or the imputer on all the data before splitting, or choosing features on all rows. Our preprocessing lives inside a pipeline that is cloned and refitted on each fold, the folds refuse shuffled splitters, and a test checks that a feature selector only sees training rows.
> **À surveiller :** c'est la pénalité la plus lourde (note technique plafonnée à 10/20). Ayez en tête un exemple précis de notre code : le `clone` dans `cross_validate`.

**4. The lender wants to catch 80% of defaults. What changes?** — *Clément (Adrian en appui)*
That's the precision–recall trade-off. Lowering the threshold catches more defaults, so recall goes up, but it also flags more good borrowers, so precision goes down. Where to stop depends on what a missed default costs compared with a refused good loan. We don't have that cost, so we report the whole curve through average precision instead of choosing a threshold.
> **À surveiller :** nous n'avons choisi aucun seuil. N'inventez pas de chiffre de précision à 80 % de rappel.

**5. What if every applicant's income rises, say with inflation?** — *Adrian*
That's covariate shift. If every income moves by the same amount, a logistic regression keeps the same order: every score moves by the same constant. Trees are different: their split points are fixed, so loans cross them. We measured it on LightGBM: shifting every numeric input by one standard deviation costs 5.4% of its average precision. It degrades, it doesn't collapse. In production we would monitor input distributions and retrain.
> **À surveiller :** l'argument « l'ordre ne change pas » ne vaut que pour un décalage additif identique pour tous. Une hausse en pourcentage change l'ordre, même pour un modèle linéaire.

**6. An applicant declares an income of ten million. What happens?** — *Oussama*
We don't clip or delete extreme values: an outlier flag is a reason to look, not proof of an error, and clipping limits computed on all the data would leak. The median imputer isn't affected. For LightGBM, an extreme value just falls on one side of a split. For the logistic regression, the scaler uses the mean and standard deviation, so one huge value can push that loan's score far. In production we'd add input range checks.
> **À surveiller :** ne prétendez pas qu'on a écrêté les valeurs : le rapport dit explicitement « no rows were removed and no values were clipped ».

**7. A new loan purpose appears that training never saw?** — *Oussama*
The one-hot encoder is set to ignore unknown categories: the new value becomes all zeros, so the loan is treated like the reference category, silently. It doesn't crash, but we don't count those cases either. It's a failure mode we documented in the risk register; in production we'd log unknown categories.
> **À surveiller :** c'est le mode d'échec F5 (doc 08). Dites honnêtement qu'aucun compteur n'est implémenté.

**8. A field is missing when you predict?** — *Oussama*
The median imputer fills it, and a missing-value indicator records that it was missing, because missingness itself carries signal. For example, loans with a missing employment length default at 23.9%, against 15.4% when it's present.

**9. Why no SMOTE and no class weights?** — *Clément (Richard en appui)*
With 15% defaults the imbalance is moderate. Reweighting or resampling mainly moves the predicted probabilities and where a 0.5 cut falls, and average precision looks at every threshold anyway. They would distort the probabilities that calibration reads. We excluded them by reasoning, not by experiment, and the report says so. If we used SMOTE, it would have to sit inside the training-fold pipeline, never before the split.
> **À surveiller :** ne dites jamais « on a testé et ça n'aidait pas » : ce n'a pas été lancé.

**10. Your final model uses the "extended" features. Are they all known at origination?** — *Oussama (Richard en appui)*
That's the right question. The six approved features are the ones we verified strictly. The extended set adds fields from the application and the credit report that we kept as a sensitivity set, and some of them, like employment length, don't have a confirmed timing in the dictionary. So we report both. On the approved set every model stays around 0.21 and loses to the grade. The extended result is the one that depends on those fields being available at application time.
> **À surveiller :** c'est le point le plus fragile du projet. Le reconnaître clairement vaut mieux que le défendre à tout prix.

**11. LightGBM overfits much more than logistic regression. Why keep it?** — *Richard*
Raw average precision can't be compared between training and validation, because the default rates differ, so we compare lift over chance. LightGBM's gap is 0.26, against 0.045 for logistic regression. But it still wins on validation and on test, with intervals above zero. The extra capacity buys more signal than it loses. Its capacity is bounded by the search ranges; we don't use early stopping, because it would need a third time split inside each fold.

**12. Why didn't the ensemble help?** — *Richard*
Averaging helps when models make different errors. Ours rank the loans almost the same way, with rank correlations between 0.91 and 0.965, so there is little left to cancel. On validation, stacking even lost slightly; on test it ties with LightGBM.

**13. Why TPE, and not grid search like in class?** — *Richard*
A grid grows with the number of settings. LightGBM has five: four values each already makes 1,024 configurations, against our budget of 30 trials, so every family would get a different budget. TPE keeps the budget equal in trials. We still checked it: an exhaustive grid on the baselines finds the same optimum as TPE.

**14. Why didn't the transformer win?** — *Adrian*
Three reasons. Our budget forced cheap trials. Tabular data with a handful of features is where tree models are strong. And the features limit every model: on the approved set, five models of very different capacity land within 0.0013 of each other on test.

**15. You scored the test set for every version. Isn't that peeking?** — *Adrian (Richard en appui)*
It would be if we had chosen after looking. The final model was fixed on validation before the test run, and nothing changed afterwards. The test scores of the other versions are descriptive only. Our protocol planned to score only the final model, so we recorded this as a deviation in the evaluation protocol document.
> **À surveiller :** ne cachez pas l'écart au protocole : il est écrit dans doc 07. L'assumer joue en votre faveur.

**16. Is your bootstrap valid? It treats loans as independent.** — *Richard*
Not entirely. Loans from the same month share the same economy, and repeat borrowers may appear, so our intervals may be too narrow. That's why we add a second reading: three seeds, and results month by month. We state it as a limitation.

**17. Could the same borrower be in training and in the test?** — *Clément (Oussama en appui)*
We can't check directly: the member ID column is empty. With a proxy fingerprint, employer title, zip code, state and first credit line, we find between 738 and 3,916 groups that cross training and validation, and their outcomes agree more than chance would. So this leakage is declared, not controlled.

**18. What is ECE? Could a lender use your probabilities?** — *Adrian*
Expected calibration error: we group loans by predicted probability and compare the average prediction with the real default rate in each group. LightGBM's is about 0.012 on test. All models under-predict a little, because the default rate rose from 13.25% in training to 15.12% in 2015. For pricing, we would recalibrate on recent data.

**19. What did the AI do, and what did you do?** — *Chacun pour son module*
- **Oussama:** "It wrote a selector that let 77 unverified fields through; I replaced it with an allowlist checked against the dictionary (A-5)."
- **Clément:** "It suggested a permutation test whose assumptions our folds break; I kept the paired bootstrap (A-2), and I qualified a synthetic-data benchmark it presented as comparable (A-7)."
- **Richard:** "It wrote much of the pipeline code; the equal budget, the folds and the decision rule are my decisions, and I caught an unfair comparison (A-3)."
- **Adrian:** "Its architecture didn't match the paper (A-4), and it stated a paper's claim as our result, in the wrong direction: our model under-predicts, it isn't over-confident (A-6)."
> **À surveiller :** le barème demande de « distinguer le design humain de l'échafaudage IA ». Chacun doit pouvoir raconter son entrée d'audit sans notes.

**20. What would you do with more time?** — *Adrian (tous)*
Not more tuning. More origination-time fields, verified one by one; a borrower identifier, to measure group leakage instead of declaring it; and loss-given-default data, to turn the ranking into a real decision with a threshold.

---

## E. Conseils pour la présentation

### Chiffres à connaître par cœur

| Quoi | Valeur |
|---|---|
| Prêts modélisés (2012–2015) | 589 249, 14,03 % de défauts |
| Train / validation / test | 306 462 · 120 790 · 161 997 prêts ; 13,25 % · 15,12 % · 14,70 % |
| Accuracy de « personne ne fait défaut » | 85,97 % |
| Baseline en validation (AP) | 0,2095, contre 0,2309 pour le grade |
| Test : LightGBM (v0.2, final) | 0,2681 [0,2634 ; 0,2732] ; hasard 0,1470 |
| Test : taux d'intérêt / grade | 0,2529 / 0,2308 |
| v0.2 − taux d'intérêt | +0,0152 [+0,0109 ; +0,0195] |
| v0.2 − grade | +0,0373 [+0,0335 ; +0,0414] |
| v0.3 − v0.2 | −0,0004 [−0,0012 ; +0,0004] : pas de différence détectable |
| Gain du changement de variables | environ 0,04 d'AP avec le même algorithme |

### Démonstration de code : quoi montrer

Ouvrez les fichiers avant de commencer, un onglet par fichier, avec la police agrandie (Ctrl et +). Chacun pilote l'écran pendant sa partie : pointez la ligne, ne lisez pas le code.

- **Oussama :**
  - `build_cohort` : la suite des filtres et l'enregistrement des lignes retirées ;
  - `select_feature_columns` : la liste autorisée ;
  - `build_preprocessor` : médiane avec indicateur de valeur manquante, catégorie « MISSING », encodeur qui ignore les catégories inconnues.
- **Clément :**
  - `rolling_origin_folds` : `min_train_periods=12` et `valid_periods=6` ;
  - `assert_temporal_order` et `assert_no_leaky_columns` ;
  - `build_baseline` (C = 1) et `calibrate`, ajusté sur la validation, jamais sur le test.
- **Richard :**
  - `_check_folds` : l'erreur levée face à un KFold ;
  - `cross_validate` : le `clone` à chaque pli ;
  - `out_of_fold_predictions` : le refus des fenêtres qui se chevauchent.
- **Adrian :**
  - `FeatureTokenizer` et la classe `ReGLU` ;
  - les constantes de `v0_4.py` : 40 000 lignes, 4 époques, 6 mois de holdout ;
  - `run_final_test.py` : le garde-fou `--confirm`.

### Notions à réviser

- **Oussama :**
  - la fuite de données (target leakage) et la revue « point-in-time » ;
  - MCAR, MAR, MNAR, et pourquoi on n'a pas supposé MCAR ;
  - la médiane plutôt que la moyenne, et les indicateurs de valeur manquante ;
  - les valeurs extrêmes : la règle 1,5 × IQR, et pourquoi on n'écrête pas.
- **Clément :**
  - le split temporel, les plis glissants, et pourquoi pas de K-fold mélangé ;
  - la p-value, l'hypothèse d'échangeabilité, l'intervalle de confiance ;
  - l'average precision, la ROC-AUC, le compromis précision–rappel ;
  - la calibration sigmoïde (Platt), et pourquoi elle se fait sur la validation.
- **Richard :**
  - TPE contre grid search, et le budget égal ;
  - le bootstrap apparié et la règle des 2 graines sur 3 ;
  - bagging, boosting, soft voting, stacking ;
  - le lift, l'écart train–validation, la diversité des erreurs.
- **Adrian :**
  - l'attention, les tokens, ReGLU, l'early stopping sur un holdout daté ;
  - l'ECE, le diagramme de fiabilité, le décalage du taux de défaut ;
  - les tests de perturbation : décalage, bruit, valeurs manquantes ;
  - pourquoi la recherche de v0.4 ne peut qu'être plus faible.

### Forme

- Ne lisez pas. Retenez les 3 idées de votre encadré « À faire passer » et les chiffres de votre partie : le texte est un appui, pas une récitation.
- Dites « I » pour votre module et « we » pour les décisions de groupe : le jury note la contribution individuelle.
- Répétez au moins deux fois avec un chronomètre, dont une fois en changeant réellement d'écran entre deux personnes.
- Quand une question porte sur un autre module, laissez répondre son propriétaire ; complétez seulement s'il le demande.
- Face à une question dont vous n'êtes pas sûr, dites ce qui a été mesuré et ce qui ne l'a pas été. « We didn't measure that » vaut mieux qu'un chiffre inventé.
