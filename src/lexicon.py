"""
Offline English word-frequency lexicon for AirKeys word decoding.

Uses `wordfreq` when installed, and ships a fast zero-dependency built-in
frequency lexicon as an automatic fallback so offline decoding always works.
"""

from typing import Dict, Optional

# Tiered everyday English words (Zipf-scale weights from ~7.0 down to ~3.4).
_BUILTIN_TIERS = [
    (
        6.8,
        "the be to of and a in that have i it for not on with he as you do at "
        "this but his by from they we say her she or an will my one all would "
        "there their what so up out if about who get which go me when make can "
        "like time no just him know take people into year your good some could "
        "them see other than then now look only come its over think also back "
        "after use two how our work first well way even new want because any "
        "these give day most us",
    ),
    (
        5.5,
        "is are was were been being am has had did does doing having made said "
        "got went came took saw knew thought told found gave felt became left "
        "put meant kept let began seemed helped showed heard played ran moved "
        "lived believed held brought happened wrote provided sat stood lost paid "
        "met included continued set learned changed led understood watched "
        "followed stopped created spoke read allowed added spent grew opened "
        "walked won offered remembered loved considered appeared bought waited "
        "served died sent expected built stayed fell cut reached killed "
        "remained suggested raised passed sold required reported decided pulled",
    ),
    (
        4.8,
        "hello world thanks thank please sorry yes okay ok sure right wrong "
        "great nice fine cool awesome bad better best big small large little "
        "long short high low old young early late fast quick slow hard easy "
        "true false real full empty open close start stop begin end try ask "
        "answer call talk chat email message note file code test run build fix "
        "app web page user data name list line word text type typing key keys "
        "keyboard surface desk table hand hands finger fingers tap taps webcam "
        "camera screen laptop phone window check look feel need want love hate "
        "hope wish wait find keep leave bring carry hold turn push pull drop "
        "pick put place stay live work play sleep eat drink walk drive travel "
        "home house room office school book paper pen water coffee food tea "
        "morning afternoon evening night today tomorrow yesterday week month "
        "always never often sometimes usually maybe really very quite too "
        "enough almost already still yet soon again together away around "
        "between under above below near far inside outside front behind",
    ),
    (
        4.1,
        "quick brown fox jumps jump jumped lazy dog pack my box with five "
        "dozen liquor jugs sphinx black quartz judge vow bright vixens dozy "
        "able about above across act action actually add address admit adult "
        "affect afford afraid after again against age agency agent ago agree "
        "ahead air allow almost alone along already also although always among "
        "amount analysis and animal another answer any anyone anything appear "
        "apply approach area argue arm around arrive art article artist as ask "
        "assume attack attention attorney audience author authority available "
        "avoid away baby back bad bag ball bank bar base beat beautiful "
        "because become bed before begin behavior behind believe benefit best "
        "better between beyond bill billion bit black blood blue board body "
        "book born both box boy break bring brother budget build building "
        "business but buy by call camera campaign can cancer candidate capital "
        "car card care career carry case catch cause cell center central "
        "century certain certainly chair challenge chance change character "
        "charge check child choice choose church citizen city civil claim "
        "class clear clearly close coach cold collection college color come "
        "commercial common community company compare computer concern condition "
        "conference congress consider consumer contain continue control cost "
        "could country couple course court cover create crime cultural culture "
        "cup current customer cut dark data daughter day dead deal death "
        "debate decade decide decision deep defense degree democrat democratic "
        "describe design despite detail determine develop development die "
        "difference different difficult dinner direction director discover "
        "discuss discussion disease do doctor dog door down draw dream drive "
        "drop drug during each early east easy eat economic economy edge "
        "education effect effort eight either election else employee end energy "
        "enjoy enough enter entire environment environmental especially "
        "establish even evening event ever every everybody everyone everything "
        "evidence exactly example executive exist expect experience expert "
        "explain eye face fact factor fail fall family far fast father fear "
        "federal feel feeling few field fight figure fill film final finally "
        "financial find fine finger finish fire firm first fish five floor "
        "fly focus follow food foot for force foreign forget form former "
        "forward four free friend from front full fund future game garden gas "
        "general generation get girl give glass go goal good government great "
        "green ground group grow growth guess gun guy hair half hand hang "
        "happen happy hard have he head health hear heart heat heavy help her "
        "here herself high him himself his history hit hold home hope hospital "
        "hot hotel hour house how however huge human hundred husband i idea "
        "identify if image imagine impact important improve in include "
        "including increase indeed indicate individual industry information "
        "inside instead institution interest interesting international "
        "interview into investment involve issue it item its itself job join "
        "just keep key kid kill kind kitchen know knowledge land language "
        "large last late later laugh law lawyer lay lead leader learn least "
        "leave left leg legal less let letter level lie life light like likely "
        "line list listen little live local long look lose loss lot love low "
        "machine magazine main maintain major majority make man manage "
        "management manager many market marriage material matter may maybe me "
        "mean measure media medical meet meeting member memory mention message "
        "method middle might military million mind minute miss mission model "
        "modern moment money month more morning most mother mouth move "
        "movement movie mr mrs much music must my myself name nation national "
        "natural nature near nearly necessary need network never new news "
        "newspaper next nice night no none nor north not note nothing notice "
        "now number occur of off offer office officer official often oh oil ok "
        "old on once one only onto open operation opportunity option or order "
        "organization other others our out outside over own owner page pain "
        "painting paper parent part participant particular particularly partner "
        "party pass past patient pattern pay peace people per perform "
        "performance perhaps period person personal phone physical pick "
        "picture piece place plan plant play player pm point police policy "
        "political politics poor popular population position positive possible "
        "power practice prepare present president pressure pretty prevent "
        "price private probably problem process produce product production "
        "professional professor program project property protect prove provide "
        "public pull purpose push put quality question quickly quite race "
        "radio raise range rate rather reach read ready real reality realize "
        "really reason receive recent recently recognize record red reduce "
        "reflect region relate relationship religious remain remember remove "
        "report represent republican require research resource respond "
        "response responsibility rest result return reveal rich right rise "
        "risk road rock role room rule run safe same save say scene school "
        "science scientist score sea season seat second section security see "
        "seek seem sell send senior sense series serious serve service set "
        "seven several shake share she shoot short shot should shoulder show "
        "side sign significant similar simple simply since sing single sister "
        "sit site situation six size skill skin small smile so social society "
        "soldier some somebody someone something sometimes son song soon sort "
        "sound source south southern space speak special specific speech spend "
        "sport spring staff stage stand standard star start state statement "
        "station stay step still stock stop store story strategy street strong "
        "structure student study stuff style subject success successful such "
        "suddenly suffer suggest summer support sure surface system table "
        "take talk task tax teach teacher team technology television tell ten "
        "tend term test than thank that the their them themselves then theory "
        "there these they thing think third this those though thought "
        "thousand threat three through throughout throw thus time to today "
        "together tonight too top total touch toward town trade traditional "
        "training travel treat tree trial trip trouble true truth try turn tv "
        "two type under understand unit until up upon us use usually value "
        "various very victim view violence visit voice vote wait walk wall "
        "want war watch water way we weapon wear week weight well west "
        "western what whatever when where whether which while white who whole "
        "whom whose why wide wife will win wind window wish with within "
        "without woman wonder word work worker world worry would write writer "
        "wrong yard yeah year yes yet you young your yourself "
        "python code script error debug test pass fail commit merge branch "
        "typing virtual surface airkeys calibrate calibration audio vision"
    ),
]


def load_english_lexicon(
    custom_words: Optional[Dict[str, float]] = None,
    max_wordfreq_words: int = 30000,
) -> Dict[str, float]:
    """
    Return a lowercase English word -> Zipf frequency mapping.

    Uses `wordfreq` if installed, otherwise falls back to the built-in lexicon.
    """
    lexicon: Dict[str, float] = {}

    try:
        import wordfreq  # type: ignore

        for word in wordfreq.top_n_list("en", max_wordfreq_words):
            if word.isalpha() and word.isascii():
                lexicon[word] = float(wordfreq.zipf_frequency(word, "en"))
    except ImportError:
        for zipf, words_str in _BUILTIN_TIERS:
            for word in words_str.split():
                w = word.strip().lower()
                if w.isalpha() and w not in lexicon:
                    lexicon[w] = zipf

    if custom_words:
        for word, zipf in custom_words.items():
            w = word.strip().lower()
            if w.isalpha():
                lexicon[w] = float(zipf)

    return lexicon
