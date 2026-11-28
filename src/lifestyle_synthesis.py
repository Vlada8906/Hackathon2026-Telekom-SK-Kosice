"""Syntetické slovenské prípady s týždenným kontextom: povrchný AI odhad vs. skrytá príčina."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

CHRONIC: dict[str, list[str]] = {
    "artériová hypertenzia": ["ramipril 5 mg", "hydrochlorotiazid 12,5 mg"],
    "diabetes mellitus 2. typu": ["metformin 1000 mg", "gliclazid 30 mg"],
    "dyslipidémia": ["atorvastatín 20 mg"],
    "astma bronchiale": ["budesonid/formoterol 160/4,5 µg"],
    "hypotyreóza": ["levotyroxín 75 µg"],
    "gastroezofageálny reflux": ["pantoprazol 40 mg"],
    "depresívna porucha": ["sertralín 50 mg"],
    "chronická bolesť chrbta": ["tramadol 50 mg"],
    "stav po hlbokej venóznej trombóze": ["warfarín 5 mg"],
    "chronická choroba obličiek": ["furosemid 40 mg"],
}

INTERACTIONS: list[tuple[str, str, str]] = [
    ("ibuprofen 400 mg", "warfarín", "NSAID + warfarín výrazne zvyšuje riziko krvácania"),
    ("ibuprofen 400 mg", "ramipril", "NSAID + ACE inhibítor + diuretikum ohrozuje obličky (AKI)"),
    ("extrakt z ľubovníka", "sertralín", "ľubovník + SSRI hrozí serotonínovým syndrómom"),
    ("klaritromycín 500 mg", "atorvastatín", "makrolid + statín zvyšuje riziko rabdomyolýzy"),
    ("ibuprofen 400 mg", "furosemid", "NSAID tlmí diuretikum a zhoršuje renálne funkcie"),
    ("extrakt z grapefruitu", "atorvastatín", "grapefruit inhibuje CYP3A4 a zvyšuje hladinu statínu"),
]

TRIGGERS: list[dict[str, Any]] = [{
        "key": "renovacia",
        "zivot": "Celý týždeň demoloval starý byt, brúsil omietky a škrabal olovnaté nátery; spal v prašnom priestore bez respirátora.",
        "skutocna": "Inhalačná expozícia stavebnému prachu, plesniam a olovu zo starých náterov počas rekonštrukcie bytu.",
        "ai": "Sezónna alergia na peľ alebo bežné prechladnutie.",
        "symptomy": ["suchý dráždivý kašeľ", "piskoty v hrudníku", "bolesti hlavy", "podráždené oči"],
        "diagnoza": "Iritácia dýchacích ciest a bronchospazmus po expozícii stavebnému prachu",
        "lieky": ["prerušiť expozíciu prachu, respirátor FFP3", "salbutamol 100 µg podľa potreby",
                  "výplach očí a nosa fyziologickým roztokom"],
    }, {
        "key": "alkohol_hlas",
        "zivot": "V piatok firemný večierok: veľa vína, málo vody, do rána spev v dyme; spal 3 hodiny a v sobotu pokračoval.",
        "skutocna": "Alkohol s dehydratáciou a hlasovou námahou spôsobili laryngofaryngeálny reflux a zápal hlasiviek.",
        "ai": "Angína alebo chrípka.",
        "symptomy": ["chrapot", "pálenie hrdla", "bolestivé prehĺtanie", "sucho v ústach"],
        "diagnoza": "Laryngitída a refluxná iritácia hlasiviek po alkohole a hlasovej námahe",
        "lieky": ["hydratácia a hlasový pokoj 48 hodín", "pantoprazol 40 mg večer", "výplach hrdla slanou vodou"],
    }, {
        "key": "interakcia",
        "zivot": "Pár dní ho bolela hlava a koleno, doma mal liek po známom bez receptu a k tomu začal brať doplnok stravy.",
        "skutocna": "Lieková interakcia medzi voľnopredajným liekom alebo doplnkom a chronickou medikáciou.",
        "ai": "Obyčajná viróza alebo únava z práce.",
        "symptomy": ["nevoľnosť", "závraty", "bolesti svalov", "tmavý moč", "skleslosť"],
        "diagnoza": "Polymorbidný pacient s podozrením na liekovú interakciu a poškodenie orgánov",
        "lieky": ["kontrola vitálnych funkcií a EKG"],
    }, {
        "key": "nocne_zmeny",
        "zivot": "Tretí týždeň v nočných zmenách po 12 hodín, doma spí 4 hodiny cez deň, kávu pije aj o druhej ráno.",
        "skutocna": "Chronická spánková deprivácia a posun cirkadiánneho rytmu pri práci na zmeny.",
        "ai": "Stres a generalizovaná úzkostná porucha.",
        "symptomy": ["búšenie srdca", "zvýšený tlak", "podráždenosť", "poruchy pamäti", "studený pot"],
        "diagnoza": "Spánková deprivácia a cirkadiánna dysfunkcia pri práci na zmeny",
        "lieky": ["režim spánku a fixný čas budenia", "prehodnotiť antihypertenzívnu liečbu", "žiadny kofeín po 14:00"],
    }, {
        "key": "chemia",
        "zivot": "V práci celý týždeň lepil a lakoval bez odsávania, miestnosť vetral len cez prestávku.",
        "skutocna": "Chronická inhalačná expozícia organickým rozpúšťadlám a lepidlám na pracovisku.",
        "ai": "Migréna alebo stres z nadčasov.",
        "symptomy": ["tupá bolesť hlavy", "závraty", "nevoľnosť", "podráždené sliznice", "únava"],
        "diagnoza": "Toxická expozícia organickým rozpúšťadlám na pracovisku",
        "lieky": ["odstrániť z expozície, zabezpečiť odsávanie", "syntomatická liečba nevoľnosti", "pečeňové testy a krvný obraz"],
    }, {
        "key": "energeticke_napoje",
        "zivot": "Pred uzávierkou vypil 3 energetické nápoje denne a k tomu 4 kávy, tekutiny nahradil kofeínom.",
        "skutocna": "Nadmerný príjem kofeínu a taurínu s dehydratáciou vyvolal sinusovú tachykardiu a tremor.",
        "ai": "Panická ataka alebo stres.",
        "symptomy": ["búšenie srdca", "tras rúk", "nespokojnosť", "bolesť na hrudníku", "nespavosť"],
        "diagnoza": "Kofeínom indukovaná tachykardia a tremor",
        "lieky": ["vysadiť energetické nápoje a kofeín", "doplniť tekutiny a elektrolyty", "EKG a kontrola tlaku"],
    }, {
        "key": "cestovanie",
        "zivot": "Týždeň na dovolenke pri mori: klimatizácia, ľadové nápoje, pouličné jedlo a málo spánku.",
        "skutocna": "Cestovná gastroenteritída s dehydratáciou po kontaminovanej vode a jedle.",
        "ai": "Stres z cestovania a jet lag.",
        "symptomy": ["hnačka", "kŕče v bruchu", "vracanie", "slabosť", "suché sliznice"],
        "diagnoza": "Cestovná gastroenteritída s dehydratáciou",
        "lieky": ["rehydratačný roztok", "dieta a pokoj", "pri horúčke a krvi v stolici kultivácia a antibiotikum"],
    }, {
        "key": "plesen",
        "zivot": "Po výmene okien v byte zostala vlhkosť; na rohu spálne rastie pleseň, ktorú len utrel.",
        "skutocna": "Dlhodobá expozícia plesňovým sporám vo vlhkom byte.",
        "ai": "Fajčenie alebo zhoršenie astmy bez zjavnej príčiny.",
        "symptomy": ["nočný kašeľ", "upchatý nos", "kýchanie", "dýchavica pri námahe"],
        "diagnoza": "Alergická bronchitída vyvolaná plesňami v domácnosti",
        "lieky": ["sanácia vlhkosti a plesne, HEPA filtrácia", "intranazálny kortikosteroid", "kontrola a úprava antiastmatickej liečby"],
    }, {
        "key": "nove_zviera",
        "zivot": "Pred dvoma týždňami si zaobstaral mačku; spí s ním v posteli a doma má nový koberec.",
        "skutocna": "Nová alergická senzibilizácia na mačaciu srsť a roztoče.",
        "ai": "Prechladnutie alebo viróza.",
        "symptomy": ["svrbenie očí", "kýchanie", "vodnatý výtok z nosa", "piskoty", "kožná vyrážka"],
        "diagnoza": "Alergická rinitída a bronchospazmus po senzibilizácii na zvieraciu srsť",
        "lieky": ["obmedziť kontakt so zvieraťom v spálni", "cetirizín 10 mg", "nosový sprej s kortikosteroidom"],
    }, {
        "key": "hladovka",
        "zivot": "Kvôli chudnutiu držal 16:8 pôst, vynechal raňajky aj soľ, pil len kávu a vodu.",
        "skutocna": "Hypoglykémia a elektrolytový rozvrat pri prerušovanom pôste a nízkom príjme soli.",
        "ai": "Únava z práce a nedostatok železa.",
        "symptomy": ["točenie hlavy", "slabosť", "potenie", "tras", "zmenené videnie"],
        "diagnoza": "Hypoglykémia a hyponatriémia pri reštriktívnom stravovaní",
        "lieky": ["pravidelné malé jedlá, doplniť soľ a tekutiny", "glykémia a elektrolyty", "prehodnotiť dávku antidiabetík"],
    }, {
        "key": "kotol",
        "zivot": "V starom dome opravoval plynový kotol a karma; večer ho bolela hlava, rodina bola malátna.",
        "skutocna": "Intoxikácia oxidom uhoľnatým pri nedokonalom spaľovaní plynu.",
        "ai": "Chrípka, ktorá sa šíri v rodine.",
        "symptomy": ["bolesť hlavy", "nevoľnosť", "závraty", "somnolencia", "ružové líca"],
        "diagnoza": "Podozrenie na intoxikáciu oxidom uhoľnatým",
        "lieky": ["okamžite na čerstvý vzduch a privolať záchranku", "kyslíková terapia", "karboxyhemoglobín a revízia kotla"],
    }, {
        "key": "suplementy",
        "zivot": "V posilňovni začal brať spaľovač tuku, kreatín a proteínové nápoje; dávky si určil sám.",
        "skutocna": "Hepatotoxicita a renálna záťaž z neoverených suplementov a nadmerného proteínu.",
        "ai": "Pretrénovanie alebo svalová horúčka.",
        "symptomy": ["bolesť pod pravým rebrom", "tmavý moč", "únava", "nechutenstvo", "opuchy členkov"],
        "diagnoza": "Poškodenie pečene a obličiek po suplementoch na chudnutie a proteíne",
        "lieky": ["vysadiť všetky suplementy", "hydratácia", "ALT, AST, kreatinín a bilirubín"],
    }, {
        "key": "horucavy",
        "zivot": "Týždeň 35 °C, v práci bez klimatizácie; pil málo, lebo sa bál častého močenia.",
        "skutocna": "Dehydratácia počas horúčav zhoršená diuretikom a ACE inhibítorom.",
        "ai": "Únava z tepla alebo nízky tlak.",
        "symptomy": ["závraty pri postavení", "sucho v ústach", "tmavý moč", "kŕče v lýtkach", "búšenie srdca"],
        "diagnoza": "Dehydratácia a hypotenzia pri horúčavách s chronickou medikáciou",
        "lieky": ["doplniť tekutiny a elektrolyty", "dočasne upraviť dávku diuretika", "kontrola kreatinínu a tlaku"],
    }, {
        "key": "slnko_fotosenzitivita",
        "zivot": "Celý víkend na chate na slnku, bez opaľovacieho krému, pričom užíva liek, ktorý ho zvyšuje.",
        "skutocna": "Fototoxická reakcia vyvolaná kombináciou slnka a fotosenzibilujúceho lieku.",
        "ai": "Alergia na slnko alebo spálenie z opaľovania.",
        "symptomy": ["červené pľuzgieriky na koži", "pálenie kože", "svrbenie", "horúčka", "bolestivosť"],
        "diagnoza": "Fototoxická dermatitída pri fotosenzibilujúcej medikácii",
        "lieky": ["studené obklady a emoliencia", "lokálny kortikosteroid",
                  "vysadiť fotosenzibilujúci liek po konzultácii, dôsledná fotoprotekcia"],
    },
]

# Osem roznych formulacii tyzdenneho kontextu na kazdy trigger. Jeden trigger tak
# uz nie je jedna sablona: model musi generalizovat cez rozne formulacie, nie
# rozpoznat jeden presny retazec (to bol 1:1 unik sablona -> trieda).
ZIVOT_VARIANTS: dict[str, list[str]] = {
    "renovacia": [
        "Celý týždeň demoloval starý byt, brúsil omietky a škrabal olovnaté nátery; spal v prašnom priestore bez respirátora.",
        "Od pondelka do piatku prerábal byt u rodičov – búral priečky, strhával tapety a obrusoval starú farbu. Maska mu prekážala, tak ju nenosil.",
        "Kúpeľňu a kuchyňu zbíjal sám. Pri demolici sa prášilo natoľko, že kuchynská linka bola po dni biela; upratoval až v nedeľu.",
        "Počas rekonštrukcie prespal priamo na stavbe, v miestnosti, kde sa ešte len brúsilo a miešal stavebný materiál.",
        "Zhodil omietky v celej izbe a zvyšky starých náterov zbrúsil flexou. Okno otváral len občas, inak pracoval v uzavretom priestore.",
        "Remeselníkov nepozval, všetko robil po večeroch po práci. Prach z brúsenia mal v nose aj v krku ešte niekoľko dní.",
        "Celý víkend strávil v byte, ktorý sa práve zbíjal – odstraňoval starú farbu z radiátorov a zárubní.",
        "Rekonštrukcia mu zabrala celý týždeň: demolícia kúpeľne, brúsenie stien a odstraňovanie olovnatých náterov zo starých okenných rámov bez akejkoľvek ochrany.",
    ],
    "alkohol_hlas": [
        "V piatok firemný večierok: veľa vína, málo vody, do rána spev v dyme; spal 3 hodiny a v sobotu pokračoval.",
        "Na oslave narodenín spieval v karaoke bare do druhej ráno, medzitým vypil asi šesť pohárov vína a takmer nič iné.",
        "Cez víkend bol na dvoch večierkoch za sebou. Hlas mal strhnutý už v sobotu, v nedeľu už len šepkal.",
        "Celý večer rozprával nahlas v zakúrenej pivnici, k tomu tvrdý alkohol. Ráno sa zobudil s vyprahnutým hrdlom a chrapotom.",
        "Sviatok oslavoval dva dni: najprv rodinný obed s vínom, potom koncert obľúbenej kapely, kde celý čas spieval.",
        "Po pracovnom teambuildingu pokračoval s kolegami v bare, kde bola hudba taká hlasná, že musel kričať. Vody vypil minimum.",
        "V piatok oslava, v sobotu svadba. Oba dni alkohol, málo spánku a veľa hovorenia až do chrapotu.",
        "Cez víkend spieval na chate pri ohni, popíjal slivovicu a spal pod holým nebom. Od nedele má problémy s hlasom.",
    ],
    "interakcia": [
        "Pár dní ho bolela hlava a koleno, doma mal liek po známom bez receptu a k tomu začal brať doplnok stravy.",
        "Bolesť kolena si liečil tabletami, ktoré dostal od suseda, a zároveň užíval bylinkový čaj na imunitu, ktorý mu odporučila dcéra.",
        "Na bolesť chrbta si kúpil voľnopredajný liek. Keďže chcel aj posilniť organizmus, pridal k tomu výživový doplnok z lekárne.",
        "Doma našiel staré balenie liekov po manželke a začal ich brať na bolesť hlavy, k tomu nejaké vitamíny z reklamy.",
        "Do pravidelnej liečby si pribral liek proti bolesti, ktorý mu poradili v lekárni, bez toho aby sa niekoho spýtal, či sa to zlučuje.",
        "Tri dni bral proti bolesti prášky z domácich zásob a k tomu doplnok na kĺby, ktorý si objednal cez internet.",
        "Keď ho začalo bolieť koleno, požičal si liek od kolegu. Súčasne začal užívať prípravok na podporu imunity.",
        "Na chrípku si kúpil voľnopredajný prípravok a zároveň pokračoval v užívaní doplnku, ktorý mu predtým odporučil známy.",
    ],
    "nocne_zmeny": [
        "Tretí týždeň v nočných zmenách po 12 hodín, doma spí 4 hodiny cez deň, kávu pije aj o druhej ráno.",
        "Kvôli práci v sklade prešiel na nočnú. Spí od siedmej rána do jedenástej, potom ho zobudia deti.",
        "Od začiatku mesiaca robí dvanásťhodinové nočné. Cez deň sa snaží spať, ale susedia robia rekonštrukciu.",
        "Strieda ranné a nočné podľa rozpisu, ktorý sa mení každý týždeň. Posledné dni spal vždy len po štyri hodiny.",
        "Pracuje v nepretrváku, aktuálne tretí týždeň nočných služieb. Kofeín pije pri každej pauze, aj nad ránom.",
        "Po prechode na nočný režim nespí viac ako päť hodín denne. Organizmus si na obrátený režim nezvykol.",
        "Celý týždeň odchádzal do práce o deviatej večer a vracal sa na obed. Spánok si delí na dve krátke časti.",
        "V nočných zmenách je už tretí týždeň za sebou, vrátane víkendov. Doma sa vyspí len dopoludnia, keď je najväčší hluk.",
    ],
    "chemia": [
        "V práci celý týždeň lepil a lakoval bez odsávania, miestnosť vetral len cez prestávku.",
        "V autoservise striekal laky v uzavretej dielni. Ochrannú masku mal len pri hrubých prácach.",
        "Pri výrobe nábytku pracoval s lepidlom a riedidlom, celé dni v miestnosti bez okien.",
        "Maľoval interiéry bytov syntetickými farbami. Priestory sa nedali poriadne vyvetrať, keďže boli prázdne a zavreté.",
        "V tlačiarni obsluhoval stroj, ktorý používa čistiace rozpúšťadlá. Cítil ich pachy celý deň.",
        "Celý týždeň strávil v lakovni, kde sa pracuje s dvojzložkovými farbami. Odsávanie tam nie je.",
        "Čistil staré stroje technickým benzínom a acetónom, a to bez rukavíc aj bez respirátora.",
        "Pri výrobe plastov trávil s chemikáliami aj dvanásť hodín denne. Vetranie bolo len provizórne.",
    ],
    "energeticke_napoje": [
        "Pred uzávierkou vypil 3 energetické nápoje denne a k tomu 4 kávy, tekutiny nahradil kofeínom.",
        "Kvôli termínu v práci pil energetické drinky od rána do večera, vodu takmer žiadnu.",
        "Posledný týždeň mal dve kávy ráno, dve poobede a dva energetické nápoje večer, aby vydržal pracovať.",
        "Namiesto jedla si dával energetické nápoje. Vraj mu to drží pozornosť pri nočnom programovaní.",
        "Denne vypil tri plechovky energetického nápoja a k tomu niekoľko silných káv. Smäd zaháňal ďalším kofeínom.",
        "Pred odovzdaním projektu nejedol takmer vôbec, len energetické nápoje a kávu. Spal po štyri hodiny.",
        "Začal piť energetické nápoje, aby zvládol dve práce. Za týždeň ich minul vyše dvadsať plechoviek.",
        "Káva ráno, energetický nápoj pred obedom a ďalší večer. Tekutiny prakticky žiadne.",
    ],
    "cestovanie": [
        "Týždeň na dovolenke pri mori: klimatizácia, ľadové nápoje, pouličné jedlo a málo spánku.",
        "Po návrate z Egypta má problémy. Celý pobyt pil vodu z vodovodu v hoteli a jedol z bufetu.",
        "Dovolenka v Turecku: all inclusive, veľa ľadu v nápojoch, studené jedlá na pláži.",
        "Týždeň strávil na ostrove, kde sa stravoval prevažne v pouličných stánkoch. Voda z kohútika bola bežná.",
        "Po ceste do Indie mal hnačky už druhý deň. Pobyt strávil v lacnejšom hoteli bez filtrácie vody.",
        "Vrátil sa z dovolenky v Grécku, kde celý týždeň jedol v tavernách a pil nápoje s ľadom z miestnej vody.",
        "Dva týždne na cestách po Balkáne, stravovanie na trhoch a v malých reštauráciách, klimatizácia v autobuse.",
        "Po zájazde v Tunisku mal zažívacie problémy. Hotel mal vlastný zdroj vody, ktorý nebol určený na pitie.",
    ],
    "plesen": [
        "Po výmene okien v byte zostala vlhkosť; na rohu spálne rastie pleseň, ktorú len utrel.",
        "V kúpeľni sa mu už roky robí čierny povlak na stenách, zvyčajne ho len prejde handrou.",
        "Pod oknom v detskej izbe je mapa vlhkosti, ktorú prekryli skriňou. Za skriňou je pleseň.",
        "Byt je v suteréne, steny sú stále chladné a na severnej strane sa drží vlhkosť aj pleseň.",
        "Po zateplení sa v byte začala zrážať voda na stenách. Za posteľou sa objavil zelený povlak.",
        "Kúpil starší dom, kde v rohu obývačky bola pleseň prekrytá nábytkom. Odvtedy ju len zamaskoval farbou.",
        "V spálni má takú vlhkosť, že sa mu rosia okná. Na strope nad posteľou vidno plesnivé fľaky.",
        "Pleseň v byte rieši len utieraním a octom, no zdroj vlhkosti zostal – zateká mu za múr.",
    ],
    "nove_zviera": [
        "Pred dvoma týždňami si zaobstaral mačku; spí s ním v posteli a doma má nový koberec.",
        "Dcéra priniesla domov mačiatko. Odvtedy sa mu zhoršil dych a ráno kýcha.",
        "Kúpili si psa, ktorý je celý deň v obývačke. Nový koberec s vysokým vlasom začali používať v rovnakom týždni.",
        "Do domácnosti pribudol králik. Spí v detskej izbe, kde sa aj kŕmi.",
        "Zaobstaral si mačku z útulku. Prvé dni mal len mierne príznaky, teraz sa to zhoršuje.",
        "Po návrate z dovolenky našiel doma novú mačku od susedov – starajú sa o ňu navzájom.",
        "V byte pribudol pes a zároveň vymenili starý koberec za nový. Odvtedy má problémy s dýchaním.",
        "Mačka spáva na jeho vankúši už tri týždne. Predtým žiadne zvieratá doma nemali.",
    ],
    "hladovka": [
        "Kvôli chudnutiu držal 16:8 pôst, vynechal raňajky aj soľ, pil len kávu a vodu.",
        "Rozhodol sa schudnúť, takže celý týždeň jedol len raz denne. Soľ z jedla vynechal úplne.",
        "Drží prerušovaný pôst a k tomu obmedzil tekutiny, lebo sa bál, že zadržiava vodu.",
        "Posledné dni jedol len večer, cez deň len kávu. Slané jedlá úplne vynechal.",
        "Skúša pôst 20:4. Za týždeň zhodil tri kilá, ale je mu stále slabo.",
        "Kvôli diéte vynechal raňajky aj obed. Pije veľa kávy, soli prijíma minimum.",
        "Rozhodol sa pre ketogénnu diétu a zároveň pre pôst. Celý týždeň takmer nič nejedol.",
        "Chce zhodiť váhu pred svadbou, preto nejedáva do večera. Namiesto jedla pije vodu a kávu.",
    ],
    "kotol": [
        "V starom dome opravoval plynový kotol a karmu; večer ho bolela hlava, rodina bola malátna.",
        "V krbe v pivnici založil oheň a zatvoril komín, aby nešiel dym do izby. Ráno bola celá rodina malátna.",
        "Opravoval plynový kotol, no naspäť nezapojil odťah. Celý večer sa v dome cítil zle.",
        "Kúrenie na chate je na plyn. Cez víkend sa v spálni nedalo dýchať, ale okno neotvorili, lebo bola zima.",
        "V garáži nechal bežať motor auta, kým niečo opravoval. Po hodine ho začala bolieť hlava.",
        "Zablokoval komínový prieduch, aby mu nešiel dym zo susedovho komína. Odvtedy sa v byte cítil unavený.",
        "Kotol v dome je starý, každý rok ho čistí sám. Tentoraz plyn nehorí dobre, ale nechal to tak.",
        "V pivnici mal plynový ohrievač vody bez odvodu spalín. Cez týždeň tam trávil celé večery.",
    ],
    "suplementy": [
        "V posilňovni začal brať spaľovač tuku, kreatín a proteínové nápoje; dávky si určil sám.",
        "Kúpil si z internetu balíček na chudnutie, k tomu proteín a aminokyseliny. Dávkovanie si nastavil dvojnásobne.",
        "Začal cvičiť, a tak si dokúpil kreatín, BCAA a spaľovač. Nič z toho nekontroloval s lekárom.",
        "V snahe rýchlo pribrať svaly berie tri rôzne proteínové prípravky denne a k tomu predtréningový stimulant.",
        "Objednal si doplnky z reklamy: kapsuly na spaľovanie tuku, proteín a kreatín. Užíva ich všetky naraz.",
        "Do jedálnička pridal päť gramov kreatínu, dvakrát denne proteín a k tomu tabletky na chudnutie.",
        "V posilňovni mu odporučili balík doplnkov. Bere ich od dvoch týždňov, dávky si upravuje sám.",
        "Chce rýchle výsledky, preto užíva spaľovač tukov, proteín, kreatín aj rôzne vitamíny v nadmerných dávkach.",
    ],
    "horucavy": [
        "Týždeň 35 °C, v práci bez klimatizácie; pil málo, lebo sa bál častého močenia.",
        "Celý týždeň boli horúčavy nad 34 stupňov. V sklade bez vetrania pracoval celé dni.",
        "V práci je bez klimatizácie, takže sa potí celý deň. Pitný režim má slabý, lebo nechce často na toaletu.",
        "Vlna horúčav zasiahla aj jeho pracovisko – hala bez vetrania, teplota nad 35 stupňov.",
        "Cez horúčavy sa vonku pracovalo celé dni. Namiesto vody pil málo, pretože sa obával inkontinencie.",
        "Týždeň strávil na stavbe pri 36 stupňoch. Vodu pil len ráno a večer, aby nemusel odchádzať z pracoviska.",
        "Kvôli horúčavám obmedzil pitie, aby nechodil na WC. Pracuje vonku na slnku.",
        "Extrémne teplo celý týždeň. V byte bez klimatizácie a v práci v hale bez vetrania.",
    ],
    "slnko_fotosenzitivita": [
        "Celý víkend na chate na slnku, bez opaľovacieho krému, pričom užíva liek, ktorý ho zvyšuje.",
        "Dva dni ležal pri bazéne bez krému. Kožu mal červenú už po prvom dni, hoci sa nespálil.",
        "Bol na horskej túre, slnko svietilo celý deň. Krém si nedal, lebo si myslel, že na horách nehrozí.",
        "Cez víkend pracoval na záhrade od rána do večera. Na koži sa mu urobili pľuzgieriky, nie bežné spálenie.",
        "Strávil celý deň na pláži, bez akejkoľvek ochrany. Pri jeho liečbe to zvyčajne robí problémy.",
        "Chata pri jazere, celý deň na vode. Opaľovací krém použil len raz, inak bol celý čas na priamom slnku.",
        "Víkend na jachte, od rána do večera na slnku. Koža mu začala reagovať už v sobotu večer.",
        "Celú sobotu strávil na tenise. Bez krému, s krátkym rukávom, pričom užíva liek zvyšujúci citlivosť na svetlo.",
    ],
}

# Alternativne formulacie priznakov, aby ani zoznam symptomov nebol konstantny.
SYMPTOM_VARIANTS: dict[str, list[str]] = {
    "suchý dráždivý kašeľ": ["kašeľ bez hlienu", "dráždivé pokašliavanie"],
    "piskoty v hrudníku": ["sipotavé dýchanie", "hvízdanie pri nádychu"],
    "bolesti hlavy": ["tlak v hlave", "bolenie hlavy"],
    "podráždené oči": ["svrbenie a štípanie očí", "začervenané oči"],
    "chrapot": ["zachrípnutý hlas", "surový hlas"],
    "pálenie hrdla": ["škriabanie v hrdle", "pálenie v krku"],
    "bolestivé prehĺtanie": ["bolesť pri prehĺtaní", "ťažké prehĺtanie"],
    "sucho v ústach": ["vyprahnuté ústa", "pocit vyschnutých úst"],
    "nevoľnosť": ["pocit na zvracanie", "tlak v žalúdku"],
    "závraty": ["točenie sveta", "nestabilita pri chôdzi"],
    "bolesti svalov": ["svalová bolestivosť", "bolenie svalov"],
    "tmavý moč": ["moč ako čaj", "tmavohnedý moč"],
    "skleslosť": ["bez nálady", "apatia"],
    "búšenie srdca": ["rýchly tep", "vnímané búšenie srdca"],
    "zvýšený tlak": ["vysoký krvný tlak", "nameraný tlak 150/95"],
    "podráždenosť": ["nervozita", "výbuchy hnevu"],
    "poruchy pamäti": ["zabúdanie", "ťažkosti s pamäťou"],
    "studený pot": ["studené potenie", "spotenie bez námahy"],
    "tupá bolesť hlavy": ["tlaková bolesť hlavy", "difúzna bolesť hlavy"],
    "podráždené sliznice": ["pálenie slizníc", "iritácia slizníc"],
    "únava": ["vyčerpanosť", "únava už od rána"],
    "tras rúk": ["roztriasajú sa ruky", "tremor rúk"],
    "nespokojnosť": ["vnútorný nepokoj", "neposednosť"],
    "bolesť na hrudníku": ["tlak na hrudníku", "pichanie pri srdci"],
    "nespavosť": ["nemôže zaspať", "prerušovaný spánok"],
    "hnačka": ["riedka stolica", "opakované riedke stolice"],
    "kŕče v bruchu": ["kŕčovité bolesti brucha", "koliky v bruchu"],
    "vracanie": ["zvracanie", "opakované zvracanie"],
    "slabosť": ["celková slabosť", "malátnosť"],
    "suché sliznice": ["vysušené sliznice", "suché pery a jazyk"],
    "nočný kašeľ": ["kašeľ v noci", "kašle hlavne nad ránom"],
    "upchatý nos": ["zacpatý nos", "nevie dýchať nosom"],
    "kýchanie": ["záchvaty kýchania", "opakované kýchanie"],
    "dýchavica pri námahe": ["zadýchava sa pri chôdzi", "dušnosť pri námahe"],
    "svrbenie očí": ["oči ho svrbia", "svrbivé oči"],
    "vodnatý výtok z nosa": ["tečie mu z nosa", "vodnatá nádcha"],
    "piskoty": ["sipotavé dýchanie", "pískanie v hrudníku"],
    "kožná vyrážka": ["vyrážka na koži", "svrbivé pupence"],
    "točenie hlavy": ["závrat", "motá sa mu hlava"],
    "potenie": ["nadmerné potenie", "spotenosť"],
    "tras": ["tremor", "roztriasanie tela"],
    "zmenené videnie": ["rozmazané videnie", "mžitky pred očami"],
    "somnolencia": ["ospalosť", "ťažko sa drží bdelý"],
    "ružové líca": ["červené líca", "nápadne ružová pokožka tváre"],
    "bolesť pod pravým rebrom": ["tlak pod pravým rebrom", "bolenie v pravom podrebrí"],
    "nechutenstvo": ["nechce jesť", "strata chuti do jedla"],
    "opuchy členkov": ["opuchnuté členky", "otekanie členkov"],
    "závraty pri postavení": ["závrat pri vstaní", "zatemnenie pred očami pri vzpriamení"],
    "kŕče v lýtkach": ["kŕče v lýtkach nôh", "sťahovanie lýtok"],
    "červené pľuzgieriky na koži": ["pľuzgieriky na koži", "červené pupence s pľuzgierikmi"],
    "pálenie kože": ["koža ho páli", "pálenie pokožky"],
    "svrbenie": ["svrbí ho koža", "intenzívne svrbenie"],
    "horúčka": ["zvýšená teplota", "teploty nad 38"],
    "bolestivosť": ["citlivosť na dotyk", "bolestivá koža"],
}

# text formulacie -> skupina; sluzi na delenie train/val tak, aby ziadna
# konkretna formulacia nepresla z trenovacej do evaluacnej mnoziny
VARIANT_GROUP: dict[str, str] = {
    text: f"{key}#{i}" for key, texts in ZIVOT_VARIANTS.items() for i, text in enumerate(texts)
}
ALL_SYMPTOM_FORMS: list[str] = list(
    dict.fromkeys([*SYMPTOM_VARIANTS, *(v for vs in SYMPTOM_VARIANTS.values() for v in vs)])
)


def variant_group(zivot: str) -> str:
    """Skupina formulacie pre dany text zivotnej situacie ('' ak nie je znama)."""
    return VARIANT_GROUP.get(zivot, "")


def pick_zivot(rng: random.Random, trigger: dict[str, Any]) -> str:
    """Nahodna formulacia tyzdenneho kontextu pre trigger."""
    return rng.choice(ZIVOT_VARIANTS.get(str(trigger["key"]), [str(trigger["zivot"])]))


def pick_symptoms(rng: random.Random, trigger: dict[str, Any]) -> list[str]:
    """Priznaky triggera s nahodne zvolenou formulaciou kazdeho z nich."""
    return [rng.choice([s, *SYMPTOM_VARIANTS.get(s, [])]) for s in trigger["symptomy"]]


CATEGORIES = {  # trigger -> (povrchná kategória AI odhadu, skrytá kategória príčiny)
    "renovacia": ("infekcia", "toxicka"), "alkohol_hlas": ("infekcia", "toxicka"),
    "interakcia": ("unava", "liekova"), "nocne_zmeny": ("stres", "spanok"),
    "chemia": ("stres", "toxicka"), "energeticke_napoje": ("stres", "toxicka"),
    "cestovanie": ("stres", "infekcna"), "plesen": ("astma", "alergia"),
    "nove_zviera": ("alergia", "alergia"), "hladovka": ("unava", "metabolicka"),
    "kotol": ("infekcia", "toxicka"), "suplementy": ("unava", "toxicka"),
    "horucavy": ("unava", "metabolicka"), "slnko_fotosenzitivita": ("alergia", "fototoxicka"),
}
HIDDEN_BY_TEXT = {t["skutocna"]: CATEGORIES[t["key"]][1] for t in TRIGGERS}
SURFACE_BY_TEXT = {t["ai"]: CATEGORIES[t["key"]][0] for t in TRIGGERS}

MUZI = "Ján Peter Marek Martin Michal Lukáš Tomáš Andrej Patrik Samuel Adam Filip Daniel".split()
ZENY = "Mária Zuzana Katarína Anna Eva Lucia Monika Petra Simona Veronika Ivana Martina".split()
PRIEZVISKA_M = "Horváth Novák Varga Tóth Baláž Lukáč Polák Šimko Kováč Hudák Gajdoš Oravec".split()
PRIEZVISKA_Z = "Horváthová Nováková Vargová Tóthová Balážová Lukáčová Poláková Šimková Kováčová Hudáková Gajdošová Oravcová".split()


def _pick_chronic(rng: random.Random, need: str | None = None) -> tuple[list[str], list[str]]:
    count = rng.choices([0, 1, 2, 3], weights=[10, 40, 38, 12])[0]
    conditions = rng.sample(list(CHRONIC), count)
    if need and need not in conditions:
        conditions.append(need)
    meds = [m for c in conditions for m in rng.sample(CHRONIC[c], k=min(2, len(CHRONIC[c])))]
    return conditions, list(dict.fromkeys(meds))


def _interaction_disease(drug: str) -> str:
    root = drug.split()[0].lower()
    return next(c for c, meds in CHRONIC.items() if any(root in m.lower() for m in meds))


def _name(rng: random.Random) -> str:
    if rng.random() < 0.5:
        return f"{rng.choice(MUZI)} {rng.choice(PRIEZVISKA_M)}"
    return f"{rng.choice(ZENY)} {rng.choice(PRIEZVISKA_Z)}"


def generate_case(rng: random.Random | None = None, idx: int = 1) -> dict[str, Any]:
    rng = rng or random.Random()
    trigger = rng.choice(TRIGGERS)
    interaction = rng.choice(INTERACTIONS) if trigger["key"] == "interakcia" else None
    need = _interaction_disease(interaction[1]) if interaction else None
    conditions, meds = _pick_chronic(rng, need)

    zivot, lieky = pick_zivot(rng, trigger), list(trigger["lieky"])
    if interaction:
        otc, drug, effect = interaction
        zivot += f" K chronickej liečbe pribudol {otc} bez kontroly interakcií."
        lieky = [f"vysadiť {otc}", f"{otc} + {drug}: {effect}",
                 "kontrola INR, kreatinínu a pečeňových testov do 48 hodín"] + lieky
    if meds:
        zivot += f" Pravidelne užíva: {', '.join(meds)}."
        lieky.append(f"pokračovať v chronickej medikácii: {', '.join(meds)}")

    return {
        "id_pacienta": f"PAC-{idx:04d}",
        "meno_priezvisko": _name(rng),
        "symptomy": pick_symptoms(rng, trigger),
        "zivot_posledny_tyzden": zivot,
        "skutocna_pricina": trigger["skutocna"],
        "ai_hlavna_pricina": trigger["ai"],
        "diagnoza": trigger["diagnoza"],
        "navrh_liekov": lieky,
        "chronicke_ochorenia": conditions,
    }


def generate_cases(n: int = 15, seed: int | None = 42, start_id: int = 1) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [generate_case(rng, start_id + i) for i in range(n)]


def evaluate(cases: list[dict[str, Any]]) -> dict[str, float | int]:
    """Presnosť naivného AI odhadu voči skrytej kategórii príčiny."""
    hits = sum(SURFACE_BY_TEXT.get(c["ai_hlavna_pricina"]) == HIDDEN_BY_TEXT.get(c["skutocna_pricina"])
               for c in cases)
    return {"n": len(cases), "triggers": len(TRIGGERS), "ai_accuracy": hits / len(cases) if cases else 0.0}


def save_jsonl(cases: list[dict[str, Any]], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n", encoding="utf-8")
    return target


if __name__ == "__main__":
    cases = generate_cases(15)
    out = save_jsonl(cases, Path("data/synthetic/lifestyle_cases.jsonl"))
    print(f"Uložených {len(cases)} prípadov do {out} | eval: {evaluate(cases)}")
