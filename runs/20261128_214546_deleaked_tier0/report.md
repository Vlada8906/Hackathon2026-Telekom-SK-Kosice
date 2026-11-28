# Dr.House eval - deleaked / tier0

- macro-F1 **1.0** | accuracy **1.0** | top-3 **1.0**
- baseline: random 0.0714 | majority 0.1025

> **Verdikt:** MEMOROVANIE FORMULACIE: valnost 1.0 je nafuknuta, lebo z 116 formulacii zivotnej situacie je 100 % pritomnych aj v tréne. Bez zivot textu model dosiahne 0.2527; to je realna generalizacia tohoto datasetu. Cislo, ktore treba citovat, je variant_disjoint.accuracy.

## Prekonanie naivnej AI (povrchna hypoteza)

`ai_hlavna_pricina` je povrchna/distraktorna hypoteza - v **100.0%** val pripadov sa nerovna skrytej pricine.
Naivna baseline = najcastejsi gold v ramci rovnakej povrchnej kategorie (`L.SURFACE_BY_TEXT`, 5 kategorii na 14 pricin).

| Metrika | Hodnota | Vyklad |
|---|---|---|
| `surface_distractor_rate` | **1.0** | podiel val, kde AI hypoteza != skutocna pricina |
| `naive_ai_accuracy` | 0.3132 | presnost povrchnej baseline |
| `beatable_share` | 0.6868 | podiel val, kde baseline nema pravdu (priestor na prekonanie) |
| `beat_naive_rate` | **0.6868** | model trafil A baseline sa mylil |
| `beat_surface_distractor_rate` | **1.0** | model trafil A AI hypoteza bola ina ako gold |
| `beat_naive_identity_rate` | 0.0 | proti identitnemu oracle (accuracy 1.0) - structuralne 0 |

## Odolnost voci zmene formulacie

- clean: **1.0**
- synonym_swap: **1.0**
- word_dropout_30: **1.0**
- swap_plus_dropout: **1.0**

## Kolko nesu klinicke polia (bez zivot textu)

- len_diagnoza: **0.2143**
- symptomy_deleaked: **0.1264**
- klinicke_bez_zivota: **0.2527**

## Uniky v datach

- prienik sablon train/val: 1.0
- podiel vstreknutych priznakov (median): 0.8333
- unikatnych sad priznakov: 946 | unikatnych zivot-sablon: 116 | unikatnych AI textov: 14
- po odstraneni vstreknutych priznakov: accuracy **1.0** na 102 vzorkach (0.5604 krytie)

## Priklady (skryta pricina | povrchna AI hypoteza | naivna baseline | model)

### DH-000031 - PREKONAL NAIVNU
- **skryta (gold)**: Inhalačná expozícia stavebnému prachu, plesniam a olovu zo starých náterov počas rekonštrukcie bytu.
- **AI hypoteza**: Sezónna alergia na peľ alebo bežné prechladnutie. (kategoria `infekcia`)
- **naivna baseline**: Alkohol s dehydratáciou a hlasovou námahou spôsobili laryngofaryngeálny reflux a zápal hlasiviek.
- **model**: Inhalačná expozícia stavebnému prachu, plesniam a olovu zo starých náterov počas rekonštrukcie bytu.
- zivot: Kúpeľňu a kuchyňu zbíjal sám. Pri demolici sa prášilo natoľko, že kuchynská linka bola po dni biela; upratoval až v nedeľu.

### DH-000032 - PREKONAL NAIVNU
- **skryta (gold)**: Hepatotoxicita a renálna záťaž z neoverených suplementov a nadmerného proteínu.
- **AI hypoteza**: Pretrénovanie alebo svalová horúčka. (kategoria `unava`)
- **naivna baseline**: Dehydratácia počas horúčav zhoršená diuretikom a ACE inhibítorom.
- **model**: Hepatotoxicita a renálna záťaž z neoverených suplementov a nadmerného proteínu.
- zivot: Začal cvičiť, a tak si dokúpil kreatín, BCAA a spaľovač. Nič z toho nekontroloval s lekárom. Pravidelne užíva: pantoprazol 40 mg.

### DH-000033 - PREKONAL NAIVNU
- **skryta (gold)**: Chronická spánková deprivácia a posun cirkadiánneho rytmu pri práci na zmeny.
- **AI hypoteza**: Stres a generalizovaná úzkostná porucha. (kategoria `stres`)
- **naivna baseline**: Cestovná gastroenteritída s dehydratáciou po kontaminovanej vode a jedle.
- **model**: Chronická spánková deprivácia a posun cirkadiánneho rytmu pri práci na zmeny.
- zivot: Od začiatku mesiaca robí dvanásťhodinové nočné. Cez deň sa snaží spať, ale susedia robia rekonštrukciu. Pravidelne užíva: pantoprazol 40 mg, ramipril 5 mg, hydrochlorotia

### DH-000034 - PREKONAL NAIVNU
- **skryta (gold)**: Nadmerný príjem kofeínu a taurínu s dehydratáciou vyvolal sinusovú tachykardiu a tremor.
- **AI hypoteza**: Panická ataka alebo stres. (kategoria `stres`)
- **naivna baseline**: Cestovná gastroenteritída s dehydratáciou po kontaminovanej vode a jedle.
- **model**: Nadmerný príjem kofeínu a taurínu s dehydratáciou vyvolal sinusovú tachykardiu a tremor.
- zivot: Namiesto jedla si dával energetické nápoje. Vraj mu to drží pozornosť pri nočnom programovaní. Pravidelne užíva: ramipril 5 mg, hydrochlorotiazid 12,5 mg.

### DH-000035 - PREKONAL NAIVNU
- **skryta (gold)**: Inhalačná expozícia stavebnému prachu, plesniam a olovu zo starých náterov počas rekonštrukcie bytu.
- **AI hypoteza**: Sezónna alergia na peľ alebo bežné prechladnutie. (kategoria `infekcia`)
- **naivna baseline**: Alkohol s dehydratáciou a hlasovou námahou spôsobili laryngofaryngeálny reflux a zápal hlasiviek.
- **model**: Inhalačná expozícia stavebnému prachu, plesniam a olovu zo starých náterov počas rekonštrukcie bytu.
- zivot: Remeselníkov nepozval, všetko robil po večeroch po práci. Prach z brúsenia mal v nose aj v krku ešte niekoľko dní. Pravidelne užíva: metformin 1000 mg, gliclazid 30 mg.

### DH-000037 - PREKONAL NAIVNU
- **skryta (gold)**: Nadmerný príjem kofeínu a taurínu s dehydratáciou vyvolal sinusovú tachykardiu a tremor.
- **AI hypoteza**: Panická ataka alebo stres. (kategoria `stres`)
- **naivna baseline**: Cestovná gastroenteritída s dehydratáciou po kontaminovanej vode a jedle.
- **model**: Nadmerný príjem kofeínu a taurínu s dehydratáciou vyvolal sinusovú tachykardiu a tremor.
- zivot: Posledný týždeň mal dve kávy ráno, dve poobede a dva energetické nápoje večer, aby vydržal pracovať. Pravidelne užíva: furosemid 40 mg.

### DH-000036 - OK
- **skryta (gold)**: Alkohol s dehydratáciou a hlasovou námahou spôsobili laryngofaryngeálny reflux a zápal hlasiviek.
- **AI hypoteza**: Angína alebo chrípka. (kategoria `infekcia`)
- **naivna baseline**: Alkohol s dehydratáciou a hlasovou námahou spôsobili laryngofaryngeálny reflux a zápal hlasiviek.
- **model**: Alkohol s dehydratáciou a hlasovou námahou spôsobili laryngofaryngeálny reflux a zápal hlasiviek.
- zivot: Sviatok oslavoval dva dni: najprv rodinný obed s vínom, potom koncert obľúbenej kapely, kde celý čas spieval. Pravidelne užíva: sertralín 50 mg.

### DH-000038 - PREKONAL NAIVNU
- **skryta (gold)**: Chronická inhalačná expozícia organickým rozpúšťadlám a lepidlám na pracovisku.
- **AI hypoteza**: Migréna alebo stres z nadčasov. (kategoria `stres`)
- **naivna baseline**: Cestovná gastroenteritída s dehydratáciou po kontaminovanej vode a jedle.
- **model**: Chronická inhalačná expozícia organickým rozpúšťadlám a lepidlám na pracovisku.
- zivot: V autoservise striekal laky v uzavretej dielni. Ochrannú masku mal len pri hrubých prácach. Pravidelne užíva: tramadol 50 mg.

### DH-000039 - PREKONAL NAIVNU
- **skryta (gold)**: Chronická inhalačná expozícia organickým rozpúšťadlám a lepidlám na pracovisku.
- **AI hypoteza**: Migréna alebo stres z nadčasov. (kategoria `stres`)
- **naivna baseline**: Cestovná gastroenteritída s dehydratáciou po kontaminovanej vode a jedle.
- **model**: Chronická inhalačná expozícia organickým rozpúšťadlám a lepidlám na pracovisku.
- zivot: Pri výrobe nábytku pracoval s lepidlom a riedidlom, celé dni v miestnosti bez okien. Pravidelne užíva: warfarín 5 mg, gliclazid 30 mg, metformin 1000 mg, hydrochlorotiazi

### DH-000040 - PREKONAL NAIVNU
- **skryta (gold)**: Chronická inhalačná expozícia organickým rozpúšťadlám a lepidlám na pracovisku.
- **AI hypoteza**: Migréna alebo stres z nadčasov. (kategoria `stres`)
- **naivna baseline**: Cestovná gastroenteritída s dehydratáciou po kontaminovanej vode a jedle.
- **model**: Chronická inhalačná expozícia organickým rozpúšťadlám a lepidlám na pracovisku.
- zivot: V práci celý týždeň lepil a lakoval bez odsávania, miestnosť vetral len cez prestávku. Pravidelne užíva: budesonid/formoterol 160/4,5 µg, levotyroxín 75 µg, hydrochloroti
