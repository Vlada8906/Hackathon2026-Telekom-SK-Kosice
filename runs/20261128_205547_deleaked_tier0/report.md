# Dr.House eval - deleaked / tier0

- macro-F1 **1.0** | accuracy **1.0** | top-3 **1.0**
- beat-naive rate **0.0** | naive AI (memorovane) 1.0
- baseline: random 0.0714 | majority 0.1013

> **Verdikt:** MEMOROVANIE: val presnost je strukturalne 1.0, lebo vsetkych 14 sablon je zaroven v tréne aj ve val. Bez zivot textu model dosiahne len 0.1868 - to je realna generalizacia tohoto datasetu.

## Odolnost voci zmene formulacie

- clean: **1.0**
- synonym_swap: **1.0**
- word_dropout_30: **1.0**
- swap_plus_dropout: **1.0**

## Kolko nesu klinicke polia (bez zivot textu)

- len_diagnoza: **0.1703**
- symptomy_deleaked: **0.0714**
- klinicke_bez_zivota: **0.1868**

## Uniky v datach

- prienik sablon train/val: 1.0
- podiel vstreknutych priznakov (median): 1.0
- unikatnych sad priznakov: 446 | unikatnych zivot-sablon: 16 | unikatnych AI textov: 14
- po odstraneni vstreknutych priznakov: accuracy **1.0** na 88 vzorkach (0.4835 krytie)

## Priklady (skutocna pricina | povrchny AI odhad | model)

### DH-000031 - OK
- **skutocna**: Dlhodobá expozícia plesňovým sporám vo vlhkom byte.
- **AI hada**: Fajčenie alebo zhoršenie astmy bez zjavnej príčiny.
- **model**: Dlhodobá expozícia plesňovým sporám vo vlhkom byte.
- zivot: Po výmene okien v byte zostala vlhkosť; na rohu spálne rastie pleseň, ktorú len utrel. Pravidelne užíva: pantoprazol 40 mg.

### DH-000032 - OK
- **skutocna**: Fototoxická reakcia vyvolaná kombináciou slnka a fotosenzibilujúceho lieku.
- **AI hada**: Alergia na slnko alebo spálenie z opaľovania.
- **model**: Fototoxická reakcia vyvolaná kombináciou slnka a fotosenzibilujúceho lieku.
- zivot: Celý víkend na chate na slnku, bez opaľovacieho krému, pričom užíva liek, ktorý ho zvyšuje. Pravidelne užíva: warfarín 5 mg, budesonid/formoterol 160/4,5 µg.

### DH-000033 - OK
- **skutocna**: Cestovná gastroenteritída s dehydratáciou po kontaminovanej vode a jedle.
- **AI hada**: Stres z cestovania a jet lag.
- **model**: Cestovná gastroenteritída s dehydratáciou po kontaminovanej vode a jedle.
- zivot: Týždeň na dovolenke pri mori: klimatizácia, ľadové nápoje, pouličné jedlo a málo spánku. Pravidelne užíva: levotyroxín 75 µg.

### DH-000034 - OK
- **skutocna**: Dlhodobá expozícia plesňovým sporám vo vlhkom byte.
- **AI hada**: Fajčenie alebo zhoršenie astmy bez zjavnej príčiny.
- **model**: Dlhodobá expozícia plesňovým sporám vo vlhkom byte.
- zivot: Po výmene okien v byte zostala vlhkosť; na rohu spálne rastie pleseň, ktorú len utrel. Pravidelne užíva: ramipril 5 mg, hydrochlorotiazid 12,5 mg.

### DH-000035 - OK
- **skutocna**: Inhalačná expozícia stavebnému prachu, plesniam a olovu zo starých náterov počas rekonštrukcie bytu.
- **AI hada**: Sezónna alergia na peľ alebo bežné prechladnutie.
- **model**: Inhalačná expozícia stavebnému prachu, plesniam a olovu zo starých náterov počas rekonštrukcie bytu.
- zivot: Celý týždeň demoloval starý byt, brúsil omietky a škrabal olovnaté nátery; spal v prašnom priestore bez respirátora.

### DH-000036 - OK
- **skutocna**: Inhalačná expozícia stavebnému prachu, plesniam a olovu zo starých náterov počas rekonštrukcie bytu.
- **AI hada**: Sezónna alergia na peľ alebo bežné prechladnutie.
- **model**: Inhalačná expozícia stavebnému prachu, plesniam a olovu zo starých náterov počas rekonštrukcie bytu.
- zivot: Celý týždeň demoloval starý byt, brúsil omietky a škrabal olovnaté nátery; spal v prašnom priestore bez respirátora. Pravidelne užíva: budesonid/formoterol 160/4,5 µg, wa

### DH-000037 - OK
- **skutocna**: Fototoxická reakcia vyvolaná kombináciou slnka a fotosenzibilujúceho lieku.
- **AI hada**: Alergia na slnko alebo spálenie z opaľovania.
- **model**: Fototoxická reakcia vyvolaná kombináciou slnka a fotosenzibilujúceho lieku.
- zivot: Celý víkend na chate na slnku, bez opaľovacieho krému, pričom užíva liek, ktorý ho zvyšuje. Pravidelne užíva: metformin 1000 mg, gliclazid 30 mg, ramipril 5 mg, hydrochlo

### DH-000038 - OK
- **skutocna**: Chronická inhalačná expozícia organickým rozpúšťadlám a lepidlám na pracovisku.
- **AI hada**: Migréna alebo stres z nadčasov.
- **model**: Chronická inhalačná expozícia organickým rozpúšťadlám a lepidlám na pracovisku.
- zivot: V práci celý týždeň lepil a lakoval bez odsávania, miestnosť vetral len cez prestávku. Pravidelne užíva: pantoprazol 40 mg.
