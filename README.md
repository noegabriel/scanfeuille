# ScanFeuille Web — scanner de documents pour mobile, 100 % dans le navigateur

Même app que la version iOS (mêmes écrans, même design), en web, et tout tourne sur le téléphone :
aucune photo n’est envoyée sur Internet.

- **Détection de la feuille** en direct dans le viseur, **capture automatique** quand elle est stable (AUTO / MANUEL).
- **Redressement** de la perspective (pleine résolution, page jusqu’à 3000 px).
- **Suppression des ombres par un vrai modèle d’IA open source** : [DocShadow](https://github.com/CXH-Research/DocShadow-SD7K)
  (ICCV 2023, licence MIT), exécuté localement avec onnxruntime-web (WebGPU, repli CPU/WASM).
- Vérification des pages : recadrage des 4 coins (avec loupe), rotation, suppression, rendu **Couleur / Gris / Original**.
- **Export PDF** (largeur A4) via la feuille de partage du téléphone (Fichiers, AirDrop, Mail…) ou téléchargement.
- **Importer des photos** de la galerie (bouton à droite du déclencheur).
- PWA : installable sur l’écran d’accueil, fonctionne hors ligne une fois chargée.

## Pourquoi c’est mieux que la version iOS pour les ombres

L’app iOS estimait l’éclairage du papier puis « éclaircissait » : dans l’ombre, le papier devenait blanc mais le
stylo et surtout le crayon devenaient pâles, parfois illisibles.

Ici :
1. Le réseau DocShadow reçoit une copie réduite de la page (512×384) et produit la même page **sans ombre**.
   Deux passes quand le GPU est disponible : la seconde efface ce qui reste des ombres très sombres.
2. On en déduit une carte de gain lisse (« sans ombre ÷ original ») qu’on applique à la page **en pleine
   résolution** : le réseau ne touche jamais au détail fin, chaque trait de stylo ou de crayon est conservé tel quel.
3. Balance des blancs sur le papier, puis une courbe qui **assombrit les tons moyens** (gamma > 1) au lieu
   d’éclaircir : le papier devient blanc et les traits de crayon gagnent en contraste.

## En ligne

https://noegabriel.github.io/scanfeuille/ (GitHub Pages, dépôt `noegabriel/scanfeuille`). Pour mettre à jour : `git push` depuis `web/`.

## Lancer en local

```bash
cd web
node serve.mjs
```

- Sur l’ordinateur : http://localhost:8080
- Sur le téléphone (même Wi-Fi) : l’adresse `https://<ip-du-mac>:8443` affichée par le serveur. L’appareil photo
  exige HTTPS ; le certificat est local et auto-signé, donc Safari affiche un avertissement : « Afficher les
  détails » → « visiter ce site web ».

Pour un vrai déploiement, n’importe quel hébergement statique en HTTPS convient (GitHub Pages, Netlify,
Cloudflare Pages…) : il suffit de servir le dossier `web/`. Le service worker ajoute lui-même les en-têtes
d’isolation (COOP/COEP) qui activent le WASM multi-thread.

Au premier lancement, l’app télécharge le modèle (~32 Mo) et le moteur (~7 Mo compressé), puis les garde en cache.

## Performances mesurées (Mac Intel, Chrome, WebGPU, machine chargée)

- Démarrage du modèle : 4 à 8 s la première fois (compilation des shaders GPU), en arrière-plan pendant qu’on cadre.
- Une page : 2 à 6 s (redressement ~0,3–1 s, 2 passes du réseau ~0,7 s chacune).
- Sans WebGPU (repli CPU) : une seule passe, nettement plus lent selon l’appareil.

Pas encore testé sur iPhone : Safari 26 a WebGPU, ce devrait être le cas rapide. Le petit badge en haut du
viseur indique « IA prête · GPU » ou « · CPU ».

## Mémoire sur iPhone

Safari ferme un onglet qui consomme trop de mémoire et le recharge (« Un problème est survenu à plusieurs
reprises »). Pour l'éviter :
- sur GPU compatible (tous les iPhone), le modèle tourne en **float16** : moitié moins de mémoire ;
- la photo est réduite dès la capture à la taille finale de la page (3000 px), pas de copies en 12 Mpx ;
- si l'app a quand même été fermée pendant un traitement, elle le détecte au redémarrage et passe en
  **mode économe** (pages de 2000 px), puis, si ça recommence, **sans IA** (méthode simple).
  Ajouter `?reset` à l'adresse pour revenir au mode normal.

## Structure

- `index.html`, `css/app.css`, `js/app.js` : écrans caméra / traitement / vérification / recadrage, export.
- `js/detector.js` : détection de la feuille (portage du scanner de bords de l’app iOS).
- `js/worker.js` : chaîne de traitement dans un Web Worker (perspective, IA, rendu, JPEG).
- `js/pdf.js` : écriture du PDF (une image JPEG par page, sans dépendance).
- `sw.js` : cache hors ligne et en-têtes d’isolation.
- `models/` : DocShadow empaqueté (squelettes ONNX float32 et float16 + poids int8 par canal partagés, reconstruits dans le navigateur).
- `vendor/ort/` : onnxruntime-web 1.31.1 (MIT).
- `tools/export_model.py` : refait `models/` à partir du modèle ONNX officiel.

### Refaire le modèle

```bash
python3 -m venv /tmp/scanfeuille-venv && /tmp/scanfeuille-venv/bin/pip install onnx onnxruntime numpy onnxconverter-common
curl -LO https://github.com/fabio-sim/DocShadow-ONNX-TensorRT/releases/download/v1.0.0/docshadow_sd7k.onnx
/tmp/scanfeuille-venv/bin/python tools/export_model.py docshadow_sd7k.onnx
```

Puis augmenter `MODEL_VERSION` dans `js/worker.js` (clé de cache). Ce que fait le script :
- fige l’entrée à 1×3×512×384 : le réseau est sensible à la taille (à 544×416 il laisse les ombres sombres) ;
- pré-optimise le graphe (10 000 → 2 700 nœuds) pour que la session démarre vite ;
- contourne un bug du backend WebGPU d’onnxruntime-web sur une convolution 9→64 canaux (entrée complétée à
  12 canaux nuls, calcul identique, vérifié couche par couche contre le CPU) ;
- quantifie les gros tenseurs en int8 par canal (~47 dB PSNR contre le float32, invisible à l’œil).

## Licences

- DocShadow : MIT, © CXH-Research ; export ONNX : MIT, © fabio-sim.
- onnxruntime-web : MIT, © Microsoft.
