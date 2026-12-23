# Detekcija feromagnetnih čestica na mikroskopskim slikama

## Opis projekta

Projekat predstavlja rješenje zadatka automatske detekcije feromagnetnih čestica na mikroskopskim slikama, korišćenjem programskog jezika Python i biblioteke OpenCV.

Za svaku detektovanu česticu određuju se položaj, površina, dimenzije i orijentacija. Rješenje je zasnovano na klasičnim metodama obrade slike, bez primjene modela mašinskog učenja.

## Metodologija

Postupak detekcije obuhvata:

1. Izdvajanje crvenog kanala ulazne slike.
2. Primjenu Gausovog filtera radi smanjenja šuma.
3. Binarizaciju slike Otsu metodom.
4. Izdvajanje tamnih pukotina između čestica Black Hat transformacijom.
5. Morfološko otvaranje i zatvaranje.
6. Izdvajanje povezanih komponenti.
7. Razdvajanje spojenih čestica transformacijom udaljenosti i kontrolisano spajanje regiona na osnovu njihove geometrije.
8. Određivanje orijentisanih graničnih pravougaonika i uklanjanje preklopljenih detekcija.

Isti algoritam primjenjuje se na sve ulazne slike. Referentne anotacije koriste se isključivo za evaluaciju rezultata, a ne kao ulaz algoritma.

## Instalacija

Potrebno je instalirati Python i biblioteke navedene u fajlu `requirements.txt`.

```bash
pip install -r requirements.txt
```

## Pokretanje programa

Iz glavnog direktorijuma projekta pokrenuti:

```bash
python src/detect.py
```

Ulazne slike nalaze se u direktorijumu `images/`.

Program generiše:

- CSV fajlove sa detektovanim česticama u direktorijumu `predictions/`;
- slike sa prikazanim detekcijama u direktorijumu `visualizations/`.

## Format izlaznih podataka

Svaki CSV fajl sadrži sljedeće kolone:

- `centroid_x`
- `centroid_y`
- `area_px`
- `major_axis_px`
- `minor_axis_px`
- `orientation_deg`

## Evaluacija

Evaluacija se vrši pomoću dostavljene skripte `grade.py` i referentnih anotacija smještenih lokalno u direktorijumu `gt/`.

```bash
python grade.py gt predictions
```

## Rezultati

| Slika | Broj detekcija | Referentni broj čestica | Mean F1 |
|---|---:|---:|---:|
| V1 | 727 | 737 | 0.6967 |
| V2 | 973 | 913 | 0.8099 |
| V3 | 499 | 463 | 0.4601 |
| V4 | 824 | 858 | 0.7378 |
| V5 | 466 | 399 | 0.5158 |
| V6 | 610 | 558 | 0.7742 |
| **Ukupni Mean F1** | | | **0.6657** |
