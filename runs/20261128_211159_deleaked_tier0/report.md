# Dr.House eval - deleaked / tier0

- macro-F1 **1.0** | accuracy **1.0** | top-3 **1.0**
- beat-naive rate **0.0** | naive AI (memorovane) 1.0
- baseline: random 0.0714 | majority 0.1025

> **Verdikt:** MEMOROVANIE FORMULACIE: valnost 1.0 je nafuknuta, lebo z 116 formulacii zivotnej situacie je 100 % pritomnych aj v tréne. Bez zivot textu model dosiahne 0.2527; to je realna generalizacia tohoto datasetu. Cislo, ktore treba citovat, je variant_disjoint.accuracy.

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

## Priklady (skutocna pricina | povrchny AI odhad | model)

### DH-000031 - OK
- **skutocna**: Inhalačná expozícia stavebnému prachu, plesniam a olovu zo starých náterov počas rekonštrukcie bytu.
- **AI hada**: Sezónna alergia na peľ alebo bežné prechladnutie.
- **model**: Inhalačná expozícia stavebnému prachu, plesniam a olovu zo starých náterov počas rekonštrukcie bytu.
- zivot: Kúpeľňu a kuchyňu zbíjal sám. Pri demolici sa prášilo natoľko, že kuchynská linka bola po dni biela; upratoval až v nedeľu.

### DH-000032 - OK
- **skutocna**: Hepatotoxicita a renálna záťaž z neoverených suplementov a nadmerného proteínu.
- **AI hada**: Pretrénovanie alebo svalová horúčka.
- **model**: Hepatotoxicita a renálna záťaž z neoverených suplementov a nadmerného proteínu.
- zivot: Začal cvičiť, a tak si dokúpil kreatín, BCAA a spaľovač. Nič z toho nekontroloval s lekárom. Pravidelne užíva: pantoprazol 40 mg.

### DH-000033 - OK
- **skutocna**: Chronická spánková deprivácia a posun cirkadiánneho rytmu pri práci na zmeny.
- **AI hada**: Stres a generalizovaná úzkostná porucha.
- **model**: Chronická spánková deprivácia a posun cirkadiánneho rytmu pri práci na zmeny.
- zivot: Od začiatku mesiaca robí dvanásťhodinové nočné. Cez deň sa snaží spať, ale susedia robia rekonštrukciu. Pravidelne užíva: pantoprazol 40 mg, ramipril 5 mg, hydrochlorotia

### DH-000034 - OK
- **skutocna**: Nadmerný príjem kofeínu a taurínu s dehydratáciou vyvolal sinusovú tachykardiu a tremor.
- **AI hada**: Panická ataka alebo stres.
- **model**: Nadmerný príjem kofeínu a taurínu s dehydratáciou vyvolal sinusovú tachykardiu a tremor.
- zivot: Namiesto jedla si dával energetické nápoje. Vraj mu to drží pozornosť pri nočnom programovaní. Pravidelne užíva: ramipril 5 mg, hydrochlorotiazid 12,5 mg.

### DH-000035 - OK
- **skutocna**: Inhalačná expozícia stavebnému prachu, plesniam a olovu zo starých náterov počas rekonštrukcie bytu.
- **AI hada**: Sezónna alergia na peľ alebo bežné prechladnutie.
- **model**: Inhalačná expozícia stavebnému prachu, plesniam a olovu zo starých náterov počas rekonštrukcie bytu.
- zivot: Remeselníkov nepozval, všetko robil po večeroch po práci. Prach z brúsenia mal v nose aj v krku ešte niekoľko dní. Pravidelne užíva: metformin 1000 mg, gliclazid 30 mg.

### DH-000036 - OK
- **skutocna**: Alkohol s dehydratáciou a hlasovou námahou spôsobili laryngofaryngeálny reflux a zápal hlasiviek.
- **AI hada**: Angína alebo chrípka.
- **model**: Alkohol s dehydratáciou a hlasovou námahou spôsobili laryngofaryngeálny reflux a zápal hlasiviek.
- zivot: Sviatok oslavoval dva dni: najprv rodinný obed s vínom, potom koncert obľúbenej kapely, kde celý čas spieval. Pravidelne užíva: sertralín 50 mg.

### DH-000037 - OK
- **skutocna**: Nadmerný príjem kofeínu a taurínu s dehydratáciou vyvolal sinusovú tachykardiu a tremor.
- **AI hada**: Panická ataka alebo stres.
- **model**: Nadmerný príjem kofeínu a taurínu s dehydratáciou vyvolal sinusovú tachykardiu a tremor.
- zivot: Posledný týždeň mal dve kávy ráno, dve poobede a dva energetické nápoje večer, aby vydržal pracovať. Pravidelne užíva: furosemid 40 mg.

### DH-000038 - OK
- **skutocna**: Chronická inhalačná expozícia organickým rozpúšťadlám a lepidlám na pracovisku.
- **AI hada**: Migréna alebo stres z nadčasov.
- **model**: Chronická inhalačná expozícia organickým rozpúšťadlám a lepidlám na pracovisku.
- zivot: V autoservise striekal laky v uzavretej dielni. Ochrannú masku mal len pri hrubých prácach. Pravidelne užíva: tramadol 50 mg.
