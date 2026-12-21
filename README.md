# Detekcija feromagnetnih čestica na mikroskopskim slikama

## Opis projekta

Projekat predstavlja domaći zadatak za automatsku detekciju feromagnetnih čestica na mikroskopskim slikama korišćenjem programskog jezika Python i biblioteke OpenCV.

Cilj je izdvajanje pojedinačnih čestica iz slike, određivanje njihovih geometrijskih karakteristika i generisanje odgovarajućih CSV fajlova.

## Metodologija

Algoritam se zasniva na klasičnim metodama obrade digitalnih slika, bez korišćenja modela mašinskog učenja.

Primijenjene tehnike su:

- Izdvajanje kanala boje
- Median filtriranje
- Globalna i adaptivna binarizacija
- Morfološko otvaranje i zatvaranje
- Naglašavanje tamnih granica između čestica
- Ekstrakcija kontura
- Konveksno zatvaranje
- Određivanje rotiranih bounding box-ova
- Procjena kvaliteta i izbor kandidata
- Generisanje CSV fajlova

## Instalacija biblioteka

U terminalu izvršiti naredbu:

`python -m pip install -r requirements.txt`

## Pokretanje programa

Iz korijenskog direktorijuma projekta izvršiti:

`python src/detect.py`

Ulazne slike nalaze se u direktorijumu `images`, generisani CSV fajlovi u direktorijumu `predictions`, a slike sa označenim detekcijama u direktorijumu `visualizations`.

## Evaluacija

Za evaluaciju algoritma korišćena je dostavljena skripta `grade.py`.

Ukoliko su referentne anotacije dostupne u direktorijumu `gt`, evaluacija se pokreće naredbom:

`python grade.py gt predictions`

Referentne anotacije koriste se isključivo za evaluaciju i ne predstavljaju ulaz algoritma za detekciju.

## Rezultati

| Slika | Broj detektovanih čestica | Mean F1 |
|---|---:|---:|
| V1 | 859 | 0.7535 |
| V2 | 1044 | 0.7792 |
| V3 | 588 | 0.5125 |
| V4 | 870 | 0.6642 |
| V5 | 470 | 0.4602 |
| V6 | 606 | 0.7577 |

**Ukupni mean F1: 0.6546**

Parametri algoritma eksperimentalno su određeni na dostavljenom skupu slika. Najveći izazov predstavljaju slike na kojima se čestice međusobno dodiruju i imaju slabo izražene granice.