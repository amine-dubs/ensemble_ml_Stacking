# Dataset : Ames Housing

Le notebook charge les données directement depuis le package R `AmesHousing`.

## Pour obtenir le CSV manuellement :

```r
install.packages("AmesHousing")
library(AmesHousing)
data <- make_ames()
write.csv(data, "AmesHousing.csv", row.names = FALSE)
```

## Description
- **2930** observations
- **81** variables (numériques + catégorielles)
- **Cible** : `Sale_Price` (prix de vente)
- **Source** : Dean De Cock (2011), Journal of Statistics Education

## Lien original
https://www.kaggle.com/datasets/prevek18/ames-housing-dataset
