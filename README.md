#music-spotify
#Playlist optimisée en Python

Comment composer la meilleure playlist possible en 60 minutes?
Ce projet de cours (L2, Paris Dauphine Tunis) y répond avec la programmation dynamique.

## Le problème
Choisir des chansons, dans l'ordre de la liste, pour maximiser la popularité totale en respectant :
- une durée maximale (60 minutes par défaut) ;
- un écart d'énergie de 2 au plus entre deux chansons qui se suivent ;
- pas plus de 3 chansons du même genre à la suite.

## La méthode
Une fonction récursive avec mémoïsation décide, pour chaque chanson, s'il vaut mieux la prendre ou la passer.

## Lancer le programme
    python music_playlist_generator.py
    python music_playlist_generator.py --time 15
    python music_playlist_generator.py --test
