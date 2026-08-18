# Rapport - Bureau d'Analyse Terrestre

## Phase 1 : ouvrir la caisse

**Chiffres**

| Lignes dans le fichier | Chargées (11 champs) | Mises de côté |
|---|---|---|
| 88 875 | 88 679 | 196 |

88 679 + 196 = 88 875, les trois nombres se recoupent.

**Décisions**

- "Ligne" = un enregistrement CSV lu par le module `csv` (qui gère les guillemets), pas juste une ligne de texte brute. Ça tombe pile sur les 88 875 lignes physiques du fichier (`wc -l`), donc aucun commentaire n'a de retour à la ligne caché dedans.
- Le lien de téléchargement donné dans le sujet est mort (`ufo-completegeocoded` sans tiret) : corrigé vers `ufo-complete-geocoded-time-standardized.csv`, le vrai nom sur le dépôt GitHub.
- Une ligne est mise de côté dès qu'elle n'a pas exactement 11 champs. Pas de tri plus fin à ce stade, juste le comptage.

**Ce qu'il y a dans les 196 lignes mises de côté**

Elles ont 12 champs au lieu de 11. Exemple :

```
['10/1/2006 12:00', '', '', '', '', '0', '', '', '((EDITORIAL COMMENT ABOUT THE UFO PHENOMEN))  ufo+alien+reptiles', '10/30/2006', '0', '0']
```

Ville/état/pays vides, `duration_seconds` à 0, latitude/longitude à 0 : ce ne sont pas des vrais signalements géolocalisés, mais des notes d'éditeur du site (NUFORC) insérées dans le même fichier, avec une virgule en trop qui décale tout après le champ `shape`. Impossible de deviner ou recaler cette virgule sans risquer de mal ranger les champs suivants, d'où la mise de côté plutôt qu'un forçage.

## Phase 2 : rien n'est du bon type

**Décision de méthode** : conversion valeur par valeur (`float()` / `datetime.strptime()` avec try/except), pas de `pd.read_csv` avec inférence automatique. Raison : une seule valeur corrompue suffit à faire basculer toute une colonne pandas en texte, en silence (c'est l'avertissement du sujet). Ici, une valeur qui résiste devient `None`, la ligne reste dans le jeu de données : 88 679 lignes en entrée, 88 679 en sortie, aucune supprimée.

**Les 4 anomalies (comptes exacts sur les 88 679 lignes de la Phase 1)**

| # | Anomalie | Champ | Compte | Origine |
|---|---|---|---|---|
| 1 | valeur vide, aucune durée donnée | `duration_seconds` | 2 | témoin |
| 2 | notation avec un backtick en suffixe (2\`, 8\`, 0.5\`) | `duration_seconds` | 3 | témoin |
| 3 | lettre au milieu d'un nombre (`33q.200088`) | `latitude` | 1 | capteur |
| 4 | heure `24:00` (hors plage 0-23) | `datetime` | 1 220 | témoin |

**Détails**

- **1 et 2** (`duration_seconds`) : sur les 5 lignes en défaut, `duration_hours_min` contient toujours la vraie durée en texte libre (ex. "eight seconds", "1/2 segundo") : le témoin a estimé une durée mais l'a mal formatée ou pas donnée en chiffres, rien à voir avec le capteur.
- **3** (`latitude`) : `longitude` de la même ligne est propre (`-105.624152`), donc pas une erreur de saisie du témoin (il ne saisit pas de coordonnées). Coordonnées géocodées automatiquement à partir de la ville : anomalie côté calcul/capteur.
- **4** (`datetime`) : 1 220 lignes, toutes avec `24:00` comme heure. Convention d'écriture humaine de minuit ("24h" plutôt que "00h"), donc côté témoin. Gros volume mais une seule cause : à corriger plus tard en `00:00` jour+1 si besoin, pas supprimé pour l'instant.

Remarque à part : `longitude` et `date_posted` n'ont aucune valeur en défaut.

## Phase 3 : le Conseil veut trier les canulars

**Règle (une phrase)** : un relevé est marqué canular si son champ `comments` contient le mot "hoax" (insensible à la casse).

**Résultat** : 802 relevés marqués canulars sur 88 679, soit 0,90 %.

**D'où vient la règle** : les éditeurs du site (NUFORC) annotent leurs commentaires entre doubles parenthèses, ex. `((NUFORC Note: Possible hoax?? PD))` ou `((HOAX??))`. C'est cette convention qui porte le mot "hoax", pas les témoins.

**Limites connues de la règle**

- Rate les canulars que l'éditeur a identifiés sans écrire "hoax" (ex. "probablement un ballon", "lanterne chinoise") : faux négatifs invisibles à cette règle.
- Attrape à tort les cas encore incertains : `((HOAX??))` avec un point d'interrogation veut dire "suspecté", pas confirmé, mais compte comme canular ici.

Classe très déséquilibrée (0,90 % de positifs) : à garder en tête pour la Phase 4 (les métriques) et la Phase 6 (le piège de l'accuracy).

## Phase 4 : le premier verdict

**Modèle** : régression logistique (`class_weight="balanced"` pour compenser le déséquilibre de la Phase 3), sur `shape` (one-hot), `duration_seconds`/`latitude`/`longitude` (numériques), `comments` (TF-IDF, 2000 mots max).

**Découpage** : 70 943 lignes d'entraînement, 17 736 de test, jamais vues pendant l'entraînement (`train_test_split`, stratifié sur le label, seed fixe).

**Résultat (sur le test uniquement)**

| Recall | Precision |
|---|---|
| 99,38 % | 100,00 % |

**À noter** : ces scores sont suspects tellement ils sont hauts, et `scikit-learn` le confirme à sa façon : le solveur n'arrive même pas à converger (`ConvergenceWarning`), signe que les deux classes sont quasiment parfaitement séparables. Ça sent la fuite de donnée plutôt qu'un excellent modèle. Vu en Phase 5.

## Phase 5 : le Conseil ne vous croit pas

**Tableau de fuite** (une ligne par champ utilisé en Phase 4)

| Colonne | Qui écrit | À quel moment | Connaissait déjà le verdict |
|---|---|---|---|
| `shape` | témoin | au moment du signalement | non |
| `duration_seconds` | témoin | au moment du signalement | non |
| `latitude` | géocodage automatique | traitement, peu après | non |
| `longitude` | géocodage automatique | traitement, peu après | non |
| `comments` | témoin, puis éditeur NUFORC (note ajoutée) | signalement, puis relecture ultérieure | **oui** |

`comments` sort du modèle : c'est le seul champ où la case 4 répond oui, et c'est exactement le champ d'où vient le mot-clé de la Phase 3.

**Avant / après (même split, même seed)**

| | Recall | Precision |
|---|---|---|
| Avant (avec `comments`) | 99,38 % | 100,00 % |
| Après (sans `comments`) | 63,12 % | 1,11 % |

**Pourquoi l'écart** : le chiffre "avant" n'avait pas le droit d'exister, le modèle lisait le mot "hoax" écrit par l'éditeur, pas un signe précurseur du canular. Sans `comments`, il ne reste que forme/durée/position, trois champs à peine corrélés avec l'étiquette : pour rattraper 63 % des vrais canulars, `class_weight="balanced"` force le modèle à signaler très large, d'où une precision proche de 1 %, à peine mieux que le hasard vu que les canulars ne pèsent que 0,9 % des lignes.

## Phase 6 : le modèle le plus bête du Bureau

**Score du stagiaire** (toujours "pas canular") : **99,10 %** de bonnes réponses.
**Score de notre modèle honnête** (Phase 5) : **48,73 %** de bonnes réponses.

Le stagiaire "gagne" sur l'accuracy. Logique : les canulars ne sont que 0,9 % du test, répondre toujours non coûte quasiment rien.

**Métrique présentée au Conseil : le recall.** Le stagiaire attrape 0 % des vrais canulars, quoi qu'il arrive : c'est justement le problème qu'on nous a demandé de résoudre. Notre modèle en attrape 63 %. L'accuracy du stagiaire est haute uniquement parce qu'elle mesure la mauvaise chose : bien répondre sur les 99,1 % de cas faciles ne dit rien sur la seule question qui intéresse le Bureau. Le fait que notre accuracy soit même plus basse que celle du stagiaire est la meilleure preuve que ce chiffre-là ne prouve rien.

## Phase 7 : plusieurs témoins, un seul événement

**Règle pour reconnaître un même événement** : même jour (date de `datetime`), même `city`, même `state`.

**Les 4 nombres**

| Événements avec >1 témoin | Témoins du plus gros | Relevés à cheval (découpe Phase 5) | Recall / Precision avant → après |
|---|---|---|---|
| 2 433 | 56 | 2 089 | 63,12 % → 58,78 % / 1,11 % → 1,01 % |

Le plus gros événement (56 témoins la même nuit) est l'exemple donné par le Conseil : Tinley Park, 31 octobre 2004.

**Commentaires dupliqués mot pour mot** : 251 textes concernant 612 lignes. En creusant, seuls 21 de ces groupes partagent aussi la date/ville/état (donc déjà couverts par la règle ci-dessus) ; les 230 autres sont des phrases courtes et génériques réutilisées sur des dates/villes sans rapport ("Falling bright light", etc.), pas des doublons d'un même événement. Décision : ne pas s'en servir pour regrouper, ça ajouterait du bruit plus que du signal.

**Nouvelle découpe** : `GroupShuffleSplit` sur la clé événement, tous les témoins d'une même nuit du même côté. L'écart avant/après est réel mais modeste : la fuite d'événements pesait moins que celle de `comments` (Phase 5).

## Phase 8 : l'ordre des choses

**Colonne de coupure : `date_posted`**, pas `datetime`. En production le système reçoit des dossiers au fil de leur arrivée au Bureau, pas au fil de la date du souvenir du témoin (des signalements de 1974 arrivent parfois en 2012). C'est `date_posted` qui reflète l'ordre réel de traitement.

| | Lignes | Proportion de canulars |
|---|---|---|
| Avant le 2012-05-13 (apprentissage) | 70 410 | 0,94 % |
| À partir du 2012-05-13 (test) | 18 269 | 0,77 % |

Recall/precision après : **54,29 % / 1,00 %** (vs 58,78 % / 1,01 % en Phase 7).

**Les deux proportions ne sont pas égales** (0,94 % vs 0,77 %). Les canulars ne sont pas répartis uniformément dans le temps : soit le rythme des signalements bidons a changé (effet mode/médiatique), soit les éditeurs NUFORC ont été plus ou moins stricts selon les années sur l'usage du mot "hoax". Dans les deux cas, la découpe temporelle est plus dure pour le modèle que la découpe aléatoire, ce qui est cohérent : en production, le futur ne ressemble jamais exactement au passé sur lequel on a appris.

## Phase 9 : les cases vides

**Les 3 colonnes les plus trouées**

| Colonne | Troué : n / % canulars | Rempli : n / % canulars |
|---|---|---|
| `country` | 12 365 / 1,16 % | 76 314 / 0,86 % |
| `state` | 7 409 / 1,30 % | 81 270 / 0,87 % |
| `duration_hours_min` | 3 017 / 2,35 % | 85 662 / 0,85 % |

Le trou n'est pas neutre : dans les trois cas, un relevé troué a une chance de canular 1,5 à presque 3 fois plus élevée qu'un relevé complet.

**Traitement retenu** : pas de remplissage par la valeur la plus fréquente (ça aurait dilué le signal qu'on vient de mesurer, exactement l'erreur que le stagiaire proposait). À la place, un indicateur booléen par colonne (`country_manquant`, `state_manquant`, `duration_hours_min_manquant`), ajouté comme feature. La case reste vide, mais son vide devient visible du modèle au lieu d'être maquillé.

Recall/precision après : 51,43 % / 1,15 % (vs 54,29 % / 1,00 % en Phase 8) : la precision progresse, ces trois indicateurs apportent un vrai signal (chiffres corrigés en Phase 10, voir plus bas).

## Phase 10 : la chaîne de traitement du Bureau

**Fuite trouvée** : `construire_table` remplissait les `duration_seconds`/`latitude`/`longitude` manquants par la médiane calculée sur le fichier entier, avant toute découpe train/test. Une miette du test fuitait dans l'apprentissage. Corrigé : la médiane est maintenant apprise dans le pipeline scikit-learn (`SimpleImputer`), donc uniquement sur le train.

`entrainer_et_evaluer` est utilisée par toutes les phases depuis la 4 : le correctif s'applique rétroactivement partout, y compris à la Phase 9 ci-dessus (déjà corrigée). Avant ce correctif, la Phase 9 avait été commitée avec 52,86 % / 1,20 % ; en relançant `analyse.py` avec la fonction corrigée, elle donne maintenant 51,43 % / 1,15 % — la vraie comparaison avant/après de cette phase.

**Proportions de canulars par partie** (même découpe temporelle qu'en Phase 8) : train 0,94 % (70 410 lignes), test 0,77 % (18 269 lignes, ~140 canulars). Pas de partie test dégénérée : assez de positifs pour que recall/precision ne soient pas de la décoration.

**Démonstration** : un relevé inventé à la main (`shape="triangle"`, `duration_seconds=120`, coordonnées de Tinley Park, un commentaire, aucun trou) passe par `modele.predict(...)` en un seul appel et ressort avec une prédiction ("canular"). Aucune étape retapée à la main.

Recall/precision après correction : **51,43 % / 1,15 %** (identique à la Phase 9 ci-dessus, cf. explication).

## Phase 11 : combien de temps ça a duré

**Méthode** : garder `duration_seconds` quand elle est renseignée et non nulle ; sinon parser `duration_hours_min` (nombres + unité en anglais, plages moyennées) ; sinon 0 si `duration_seconds` valait explicitement 0. Exception : si `duration_hours_min` mentionne "year"/"month", la valeur est jugée peu fiable (récit d'un phénomène récurrent, pas d'une observation) et écartée.

| Toujours inutilisable | Contradictions (secondes à 0/absente, texte clair) | Durée médiane | > 1 jour |
|---|---|---|---|
| 63 | 12 | 120 s | 158 |

**3 durées les plus longues** (`duration_seconds` brute) : 97 836 000 s ("31 years"), 82 800 000 s ("23000hrs", relevé marqué canular), 66 276 000 s ("21 years"). Ce sont des récits de phénomènes récurrents sur plusieurs années, pas la durée d'une observation : écartées du calcul (règle "year"/"month" ci-dessus). La médiane à 120 s, cohérente avec une observation de quelques minutes, confirme que la décision tient.

**Exemple de contradiction** : `duration_seconds=0.0` mais `duration_hours_min="several hours"` → durée retenue 14 400 s.

Recall/precision avec `duree_utilisable` à la place de `duration_seconds` : **52,86 % / 1,12 %** (vs 51,43 % / 1,15 % en Phase 10).

## Phase 12 : la ville et l'heure

**Ville** : 22 018 villes distinctes, dont 14 177 qui n'apparaissent qu'une fois. Règle : encodage par fréquence (nombre d'occurrences dans le train), une seule colonne numérique au lieu d'un one-hot à 22 018 colonnes. L'encodeur (`EncodeurFrequence`) est fitté dans le pipeline, sur le train uniquement — même logique que la médiane de la Phase 10, appliquée ici à un comptage plutôt qu'à une moyenne.

**Heure** : encodage cyclique (`sin`/`cos` sur l'heure convertie en angle). Distance entre 23h et 0h : **0,261**. Distance entre 23h et 20h : **0,765**. 23h est bien plus proche de 0h que de 20h, comme attendu dans une journée qui boucle.

**Shape** : 29 formes → **27** après fusion de deux paires visiblement identiques : `changed`→`changing`, `round`→`circle`.

**Largeur du tableau** : 34 → 37 colonnes (un one-hot naïf sur la seule ville en aurait ajouté 22 018).

Recall/precision : **53,57 % / 1,30 %** (vs 52,86 % / 1,12 % en Phase 11).

## Récapitulatif Partie 2 (recall / precision, sur la découpe temporelle depuis la Phase 8)

| Phase | Recall | Precision | Ce qui a changé |
|---|---|---|---|
| 7 (découpe par événement) | 58,78 % | 1,01 % | plus de témoins d'un même événement à cheval train/test |
| 8 (découpe temporelle) | 54,29 % | 1,00 % | découpe par `date_posted` au lieu d'aléatoire |
| 9 (indicateurs de trou) | 51,43 %* | 1,15 %* | ajout de 3 indicateurs de valeur manquante |
| 10 (médiane sur train seul) | 51,43 % | 1,15 % | fuite de médiane corrigée (rétroactif sur la Phase 9) |
| 11 (durée reconstruite) | 52,86 % | 1,12 % | `duree_utilisable` remplace `duration_seconds` |
| 12 (ville + heure) | 53,57 % | 1,30 % | ville en fréquence, heure cyclique, formes fusionnées |

*Chiffres de la Phase 9 corrigés a posteriori par le correctif de la Phase 10, voir cette section.

Le fil : chaque phase corrige une façon différente de tricher (fuite de groupe, fuite temporelle, trou maquillé, fuite de pipeline, colonne mal exploitée, encodage naïf), et le recall ne remonte vraiment qu'à partir du moment où on ajoute de l'information légitime (Phases 9, 11, 12) plutôt que de simplement retirer de la triche (Phases 7, 8).

# Partie 3 : défendre une décision

## Phase 13 : la facture du Bureau

**Grille de coûts** : canular manqué = 30 crédits, relevé honnête marqué canular = 2 crédits, les deux cas corrects = 0.

| Frontière | Facture |
|---|---|
| 0,05 - 0,20 | 36 258 crédits |
| 0,30 | 34 948 |
| 0,40 | 23 874 |
| 0,50 (défaut) | 13 302 |
| 0,60 | 6 458 |
| 0,70 | 4 354 |
| **0,78 (retenue)** | **4 112** |
| 0,90 | 4 204 |

**Frontière retenue : 0,78.** Facture à 0,5 : 13 302 crédits. Facture à 0,78 : 4 112 crédits. Écart : **9 190 crédits économisés**, juste en déplaçant la frontière, sans retoucher le modèle.

**À partir d'ici, 0,78 est la frontière officielle du Bureau** : tout recall/precision cité dans la suite du rapport (Phases 15 à 17) est calculé avec cette frontière, pas le 0,5 par défaut utilisé jusqu'à la Phase 12. C'est pour ça que les nombres semblent chuter : ce n'est pas le modèle qui change, c'est la règle de décision.

**Contre-intuitif** : un canular manqué coûte 15 fois plus qu'une fausse alerte, on pourrait croire qu'il faut baisser la frontière pour rattraper plus de canulars. C'est faux ici : notre precision est si basse (~1 %) qu'en dessous de 0,5 le modèle ne fait quasiment qu'ajouter des fausses alertes, pas de vrais canulars en plus. Chaque fausse alerte ne coûte que 2 crédits, mais il y en a des milliers, et la note grimpe plus vite qu'elle ne baisse.

## Phase 14 : une promesse à 80 %

**10 tranches, ~1 827 relevés chacune** (probabilités du test découpées en déciles) :

| Probabilité annoncée | Canulars réels |
|---|---|
| 0,30 | 0,27 % |
| 0,37 | 0,16 % |
| 0,40 | 0,49 % |
| 0,43 | 0,99 % |
| 0,46 | 0,66 % |
| 0,49 | 0,77 % |
| 0,52 | 0,82 % |
| 0,56 | 1,26 % |
| **0,65** | **1,97 %** |

**Le système est très largement trop confiant** : écart moyen annoncé - réel de +0,45. Quand il annonce 65 % de chances de canular, la vraie proportion dans cette tranche est de 2 %. Le classement est correct (les tranches à proba plus haute contiennent bien plus de vrais canulars), mais le chiffre affiché est sans rapport avec la réalité — exactement le piège décrit par la conseillère.

**Recalibrage** : `IsotonicRegression` apprise sur le train, appliquée au test. Après correction, les tranches basses tombent bien plus près de la réalité (ex. 0,31 % annoncé pour 0,20 % observé, 1,22 % pour 1,29 % observé) — un écart de quelques dixièmes de point au lieu de 45 points.

## Phase 15 : deux analystes, deux chiffres

**Partie test : 18 269 relevés, dont seulement 140 canulars réels.** C'est ce chiffre qui explique tout ce qui suit.

**Méthode** : 1 000 rééchantillonnages avec remise du test (le modèle ne change pas, seul le tirage change), recall/precision recalculés à chaque tirage avec la frontière de la Phase 13 (0,78), intervalle à 95 % pris sur la distribution.

| Métrique | Intervalle à 95 % |
|---|---|
| Recall | [1,41 % ; 7,63 %] |
| Precision | [3,77 % ; 20,76 %] |

**Réponse au Conseil sur les deux analystes (0,31 vs 0,34)** : avec seulement 140 canulars dans le test, le recall varie du simple au quintuple selon le tirage et la precision du simple au quintuple aussi — l'écart de 0,03 entre les deux analystes ne sort pas du bruit d'échantillonnage, donc ce chiffre seul ne permet pas de choisir entre eux ; il faut trancher sur un autre critère (par exemple le coût en crédits de la Phase 13).

**Chiffres nus bannis à partir d'ici** : tout recall/precision cité plus loin dans ce rapport s'entend avec cette marge implicite.

## Phase 16 : trois dossiers sur le bureau

**Dossier par dossier** (frontière = 0,78, contribution = valeur transformée × coefficient) :

| Dossier | Relevé | Proba | Ce qui pousse la décision |
|---|---|---|---|
| Forte confiance | Neuseddin (Allemagne), 30/06/2008, triangle | 0,861 | `duree_utilisable` (+1,05), `latitude` (+0,46), `state_manquant` (-0,42) |
| Juste au-dessus | Rio Rancho, 22/09/2012, cone | 0,782 | `duration_hours_min_manquant` (+0,85), `longitude` (-0,69), `heure_sin` (+0,34) |
| Canular manqué | Porterville, 23/03/2012, disk | 0,745 | `duration_hours_min_manquant` (+0,85), `longitude` (-0,78), `shape_disk` (+0,40) |

Le premier bascule sur une durée et une position atypiques ; le deuxième et le troisième sont poussés quasiment par les mêmes deux colonnes (le trou de durée, la longitude) mais l'un franchit 0,78 et l'autre non de justesse — la frontière tranche des dossiers qui se ressemblent, pas des cas caricaturaux.

**Classement global** (perte de recall quand la colonne est mélangée, 10 répétitions) :

| Colonne | Perte de recall |
|---|---|
| `duration_hours_min_manquant` | 0,0307 |
| `shape` | 0,0286 |
| `heure_sin` | 0,0271 |
| `longitude` | 0,0093 |
| `duree_utilisable` | 0,0071 |
| `heure_cos` | 0,0071 |
| `city` | 0,0043 |
| `latitude` | 0,0021 |
| `state_manquant` | 0,0014 |
| `country_manquant` | 0,0000 |

**Surprise** : `country_manquant` a une importance nulle alors que `country` est la colonne la plus trouée de tout le fichier (12 365 trous, Phase 9). Une fois `state_manquant` et `duration_hours_min_manquant` dans le modèle, elle n'apporte plus rien — les trous sont corrélés entre eux, et ce troisième indicateur est redondant plutôt qu'utile.

Le classement global dit que le trou de durée et la forme comptent le plus *en moyenne* ; les dossiers individuels montrent que sur un cas précis, ce sont souvent deux colonnes seulement qui font tout le travail, pas les neuf.

## Phase 17 : l'angle mort du Bureau

**4 zones** (`us`, `ca`, `gb`, `autre` — le reste du monde, pays vide compris) :

| Zone | n | % canulars | Recall | Precision |
|---|---|---|---|---|
| us | 15 388 | 0,70 % | 4,67 % | 23,81 % |
| ca | 617 | 1,13 % | 0,00 % | 0,00 % |
| gb | 178 | 2,81 % | 0,00 % | 0,00 % |
| autre | 2 086 | 1,01 % | 4,76 % | 3,45 % |
| **global** | 18 269 | — | 4,29 % | 11,54 % |

La moyenne globale (recall 4,29 %) cache un système qui ne rattrape **rien du tout** au Canada et au Royaume-Uni. Mais `ca` et `gb` pèsent 617 et 178 relevés : d'après la Phase 15 (140 canulars suffisent à faire bouger le recall de plusieurs points), un recall à 0,00 % sur 178 lignes contenant ~5 canulars n'est pas une preuve d'échec, c'est un échantillon trop petit pour conclure quoi que ce soit.

**Décision : une seule frontière pour tout le monde, pas une par zone.** Trois raisons : (1) le modèle a très peu vu de données hors des États-Unis (moins de 21 % du fichier), donc ses probabilités hors zone US sont probablement aussi mal calibrées qu'inutiles à optimiser séparément ; (2) `ca` et `gb` sont trop petits pour calculer une frontière propre à eux sans que ce soit du bruit (encore la Phase 15) ; (3) le vrai problème n'est pas la frontière, c'est que le modèle n'a jamais assez appris hors des États-Unis pour qu'une frontière, quelle qu'elle soit, le rende bon là-bas.

## Phase 18 : la transmission d'archive

**La courbe** (années à ≥ 100 relevés, 1964-2014) :

![Proportion de canulars par année](canulars_par_annee.png)

**Elle n'est pas plate.** De 1994 à 2004 le taux tourne autour de 0,1-0,3 %. Il grimpe fort de 2005 à 2008 (jusqu'à 2,64 %), redescend en 2009-2013, remonte en 2014. Exactement le scénario du Conseil : une politique de marquage qui a changé au fil du temps, probablement plus stricte au milieu des années 2000.

**L'épreuve** (même découpe ancien → récent que la Phase 8, mais avec le pipeline final) :

| | Recall | Precision |
|---|---|---|
| Phase 8 (premier pipeline, seuil 0,5) | 54,29 % | 1,00 % |
| Pipeline final (seuil 0,78, Phase 13) | 4,29 % | 11,54 % |

Cette comparaison mélange deux choses (le pipeline a changé ET le seuil a changé), donc elle ne mesure pas la dérive proprement — c'est la courbe ci-dessus qui le fait. Ce qu'on peut dire : le pipeline final n'est pas épargné par la dérive, puisque son évaluation "ancien → récent" est justement cette même découpe qui traverse la zone de forte hausse (2005-2008).

**Surveillance sans jamais connaître la vérité** :

1. **Taux de signalement du modèle** (proportion de relevés marqués canular chaque semaine). Le vrai taux de canulars n'est jamais connu en production, mais si le modèle se met à signaler deux fois plus ou deux fois moins que d'habitude, quelque chose a changé côté données ou côté modèle.
2. **Proportion des trois indicateurs de trou** (`country_manquant`, `state_manquant`, `duration_hours_min_manquant`) parmi les relevés reçus. La Phase 9 a montré qu'ils sont corrélés au canular ; si leur fréquence bouge, la population reçue a changé de nature même sans qu'on sache encore si c'est plus ou moins de canulars.

**Fréquence** : hebdomadaire (à l'échelle du fichier, environ 100 relevés par semaine en moyenne, assez pour que le taux ne soit pas du bruit pur).

**Seuil de rappel des analystes** : le taux de signalement hebdomadaire sort de l'intervalle [moitié ; double] de sa moyenne mobile sur 8 semaines, ou la proportion d'un des trois indicateurs de trou varie de plus de 5 points de pourcentage d'une semaine à l'autre.
