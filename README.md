# AutoIA - Application de Prédiction Automobile

Cette application desktop permet de prédire les prix des voitures en utilisant différents algorithmes d'intelligence artificielle.

## Fonctionnalités

- Interface graphique moderne et intuitive
- 6 algorithmes différents :
  - Régression Linéaire
  - Random Forest
  - Clustering
  - ARIMA
  - Validation Croisée
  - Réseau de Neurones
- Visualisation des résultats avec graphiques
- Calcul des scores MSE
- Données automobiles générées aléatoirement

## Installation

1. Assurez-vous d'avoir Python 3.7+ installé
2. Installez les dépendances :
```bash
pip install -r requirements.txt
```

## Utilisation

1. Lancez l'application :
```bash
python main.py
```

2. Sur la page d'accueil :
   - Cliquez sur "Entrer" pour accéder aux algorithmes
   - Cliquez sur "Sortir" pour quitter l'application

3. Sur la page des algorithmes :
   - Choisissez un algorithme
   - Entrez les valeurs des caractéristiques (taille du moteur, puissance, poids)
   - Pour certains algorithmes, entrez des paramètres supplémentaires (k pour le clustering, p,d,q pour ARIMA)
   - Utilisez les boutons :
     - "Prédire" pour obtenir une prédiction
     - "Afficher Graphique" pour visualiser les résultats
     - "Afficher Score MSE" pour voir la performance du modèle

## Structure des Données

L'application utilise des données automobiles générées avec les caractéristiques suivantes :
- Taille du moteur (1.0 - 5.0 L)
- Puissance (60 - 300 ch)
- Poids (1000 - 2500 kg)
- Prix (10000 - 50000 €)

## Auteur

Dr. EL MKHALET MOUNA 