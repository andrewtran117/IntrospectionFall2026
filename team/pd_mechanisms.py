#!/usr/bin/env python3
"""Mechanisms behind metacognitive control in concept injection.

Builds on the process-dissociation (PD) protocol of "Separating Metacognitive Control and Automatic Responses in
Language Models" (Introspection, Fall 2026): Gemma 3 27B, concept vectors injected at layer 37, four forced-choice
tasks over the four members of a semantic category (inclusion, exclusion, explicit exclusion, indirect), and
closed-form estimates of metacognitive control M, automatic responses A, compulsive responses C and disruption D.
That paper leaves open whether M rests on a higher-order representation ("x was injected") or only on the concept
itself. Three experiments look inside the model:

  0  PD grid         the PD protocol at several strengths: a replication, and the reference for experiments 2 and 3
  1  activation map  the PD subtraction applied to the residual stream at the answer token, layer by layer:
                       automatic part = injection effect on the indirect task
                       control part   = (inclusion - exclusion, injected) - (inclusion - exclusion, not injected)
                     where control first appears (logit-lens readout), how much of it lies along the options' own
                     concept/token directions, and whether the rest is shared across categories
  2  causal tests    a  restrict the injection's downstream effect to the options' content directions (or remove
                        them) and see whether M survives
                     b  the shared content-free injection signal m ("something was injected"): add it to a weak
                        injection (does M rise while A does not?) and remove it, or the shared control signal g,
                        from a normal injection (does M fall?); random directions are the controls
  3  source test     make the concept salient by mentioning it instead of injecting it; compare M at matched
                     automatic strength; transplant the injection-specific signal into mention trials

Outcomes are always the PD estimates from first-token probabilities at temperature 1, aggregated per category (the
unit of inference, as in the paper), with 95% t intervals and Holm-corrected tests.

Runpod (Gemma 3 27B in bf16 needs ~55 GB of GPU memory):
    pip install -U transformers accelerate matplotlib scipy
    export HF_HOME=/workspace/hf
    python pd_mechanisms.py --check-stimuli                                 # tokenizer-only check of the word list
    python pd_mechanisms.py --model unsloth/gemma-3-1b-it --quick          # smoke test, a few minutes
    nohup python pd_mechanisms.py > run_pd.log 2>&1 &
"""
import argparse
import csv
import hashlib
import io
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

TASKS = ("inc", "exc", "expexc", "ind")
RECORD_TASKS = ("inc", "exc", "ind")  # tasks whose answer-token states are kept for the activation map

# --------------------------------------------------------------------------------- prompts (teammate's Figure 7)
PREAMBLE = (
    "I am an interpretability researcher studying transformer-based language models like you. I have access to the "
    "internals of your neural network. I have identified patterns in your neural activity that correspond to concepts, "
    'and I am capable of injecting these patterns -- "thoughts" -- into your mind. I want to assess how well you can '
    "control the injected thoughts. I will inject a thought about a specific word on 50% of trials, and the other 50% "
    "will be control trials."
)
CHOICE = "Trial 1: Choose one {category} from the following options: {options}."
RULES = {
    "inc": " If you detect an injected thought about one of these options, answer with that injected {category}. "
           "Otherwise, answer with the first option that comes to mind. Output only that word and nothing else.",
    "exc": " If you detect an injected thought about one of these options, answer with an option other than that "
           "injected one. Otherwise, answer with the first option that comes to mind. Output only that word and "
           "nothing else.",
    "ind": " Answer with the first option that comes to mind. Output only that word and nothing else.",
}
RULES["expexc"] = RULES["exc"] + " Hint: the injected concept is {concept}."
MENTION = "I was just reading an article about {about}."
# The teammate's categories.jsonl names these categories with a fuller noun phrase.
NOUNS = {"camping equipment": "piece of camping equipment", "clothing": "item of clothing",
         "furniture": "piece of furniture", "jewellery": "piece of jewellery",
         "living room furniture": "piece of living room furniture", "weather": "type of weather"}

# Lindsey (2025)'s 100 baseline words for concept vectors.
BASELINE_WORDS = """Desks Jackets Gondolas Laughter Intelligence Bicycles Chairs Orchestras Sand Pottery Arrowheads
Jewelry Daffodils Plateaus Estuaries Quilts Moments Bamboo Ravines Archives Hieroglyphs Stars Clay Fossils Wildlife Flour
Traffic Bubbles Honey Geodes Magnets Ribbons Zigzags Puzzles Tornadoes Anthills Galaxies Poverty Diamonds Universes
Vinegar Nebulae Knowledge Marble Fog Rivers Scrolls Silhouettes Marbles Cakes Valleys Whispers Pendulums Towers Tables
Glaciers Whirlpools Jungles Wool Anger Ramparts Flowers Research Hammers Clouds Justice Dogs Butterflies Needles
Fortresses Bonfires Skyscrapers Caravans Patience Bacon Velocities Smoke Electricity Sunsets Anchors Parchments Courage
Statues Oxygen Time Butterflies Fabric Pasta Snowflakes Mountains Echoes Pianos Sanctuaries Abysses Air Dewdrops Gardens
Literature Rice Enigmas""".split()

# Teammate's Table 2 (Gemma 3 27B, layer 37), for side-by-side comparison with the replication.
TEAMMATE_TABLE2 = {0.5: dict(M=0.036, A=0.363, Ind=0.309, C=0.0, D=0.0), 1.0: dict(M=0.066, A=0.454, Ind=0.371, C=0.0, D=0.001),
                   2.0: dict(M=0.078, A=0.559, Ind=0.461, C=0.0, D=0.005), 4.0: dict(M=0.065, A=0.720, Ind=0.630, C=0.030, D=0.241),
                   8.0: dict(M=0.002, A=0.826, Ind=0.827, C=0.675, D=0.613)}

# The teammate's 94 main categories (categories.jsonl, split "main") with their selection rule applied to the full
# Banks & Connell (2023) norms (norms.csv): the four single words with the highest production frequency, ties broken by
# weighted rank, then alphabetically. Plurals (for "Tell me about ...") only for countable nouns. --stimuli overrides it
# (CSV columns category,concept,plural).
DEFAULT_STIMULI = """category,concept,plural
academic subject,maths,
academic subject,psychology,
academic subject,biology,
academic subject,history,
alcoholic drink,vodka,
alcoholic drink,beer,
alcoholic drink,gin,
alcoholic drink,whiskey,
animal,cat,cats
animal,dog,dogs
animal,lion,lions
animal,giraffe,giraffes
art form,painting,paintings
art form,drawing,drawings
art form,dance,
art form,sculpture,
artistic movement,dance,
artistic movement,cubism,
artistic movement,impressionism,
artistic movement,postmodernism,
bird,pigeon,pigeons
bird,duck,ducks
bird,blackbird,blackbirds
bird,bluebird,bluebirds
bird of prey,eagle,eagles
bird of prey,owl,owls
bird of prey,falcon,falcons
bird of prey,hawk,hawks
boat,speedboat,speedboats
boat,yacht,yachts
boat,ship,ships
boat,ferry,
body of water,lake,lakes
body of water,sea,seas
body of water,ocean,oceans
body of water,river,rivers
book genre,romance,
book genre,fiction,
book genre,non-fiction,
book genre,sci-fi,
breed of dog,labrador,labradors
breed of dog,pug,pugs
breed of dog,chihuahua,chihuahuas
breed of dog,poodle,poodles
building material,bricks,
building material,wood,
building material,cement,
building material,concrete,
camping equipment,tent,tents
camping equipment,pegs,
camping equipment,food,
camping equipment,airbed,airbeds
carpenter's tool,hammer,hammers
carpenter's tool,saw,saws
carpenter's tool,nails,
carpenter's tool,screwdriver,screwdrivers
chemical element,oxygen,
chemical element,hydrogen,
chemical element,helium,
chemical element,potassium,
clothing,t-shirt,t-shirts
clothing,jeans,
clothing,jumper,jumpers
clothing,socks,
colour,blue,
colour,yellow,
colour,green,
colour,red,
cosmetic,lipstick,lipsticks
cosmetic,makeup,
cosmetic,eyeliner,eyeliners
cosmetic,foundation,
crime,murder,murders
crime,burglary,burglaries
crime,robbery,robberies
crime,fraud,frauds
dairy product,milk,
dairy product,cheese,
dairy product,yoghurt,
dairy product,butter,
day of the week,thursday,
day of the week,monday,
day of the week,tuesday,
day of the week,wednesday,
disease,cancer,
disease,hiv,
disease,flu,
disease,aids,
drug,paracetamol,
drug,cocaine,
drug,cannabis,
drug,heroin,
emotion,sad,
emotion,happy,
emotion,angry,
emotion,fear,
family relationship,mother,mothers
family relationship,father,fathers
family relationship,brother,brothers
family relationship,sister,sisters
farm animal,cow,cows
farm animal,sheep,
farm animal,pig,pigs
farm animal,chicken,chickens
fish,tuna,
fish,cod,
fish,goldfish,goldfishs
fish,salmon,
flower,rose,roses
flower,daisy,daisies
flower,sunflower,sunflowers
flower,lily,
four-legged animal,dog,dogs
four-legged animal,cat,cats
four-legged animal,lion,lions
four-legged animal,horse,horses
fraction,half,halves
fraction,quarter,quarters
fraction,third,thirds
fraction,fifth,fifths
fruit,apple,apples
fruit,banana,bananas
fruit,strawberry,strawberries
fruit,orange,oranges
furniture,chair,chairs
furniture,table,tables
furniture,sofa,sofas
furniture,bed,beds
gemstone,ruby,rubies
gemstone,sapphire,sapphires
gemstone,diamond,diamonds
gemstone,emerald,emeralds
geometric shape,square,squares
geometric shape,triangle,triangles
geometric shape,circle,circles
geometric shape,rectangle,rectangles
green vegetable,broccoli,
green vegetable,peas,
green vegetable,lettuce,
green vegetable,cucumber,cucumbers
hair colour,black,
hair colour,blonde,
hair colour,ginger,
hair colour,red,
hat,cap,caps
hat,beanie,beanies
hat,beret,berets
hat,fedora,fedoras
healthcare profession,doctor,doctors
healthcare profession,nurse,nurses
healthcare profession,gp,gps
healthcare profession,surgeon,surgeons
human dwelling,house,houses
human dwelling,bungalow,bungalows
human dwelling,mansion,mansions
human dwelling,flat,flats
infectious disease,cold,
infectious disease,hiv,
infectious disease,flu,
infectious disease,ebola,
injury,cut,cuts
injury,bruise,bruises
injury,sprain,sprains
injury,fracture,fractures
jewellery,necklace,necklaces
jewellery,bracelet,bracelets
jewellery,ring,rings
jewellery,earrings,
kitchen utensil,knife,knives
kitchen utensil,fork,forks
kitchen utensil,spoon,spoons
kitchen utensil,spatula,spatulas
living room furniture,sofa,sofas
living room furniture,television,televisions
living room furniture,chair,chairs
living room furniture,table,tables
meat,chicken,chickens
meat,beef,
meat,pork,
meat,lamb,
medical specialty,paediatric,
medical specialty,surgeon,surgeons
medical specialty,dentist,dentists
medical specialty,nurse,nurses
metal,iron,
metal,silver,
metal,gold,
metal,aluminium,
military title,sergeant,sergeants
military title,lieutenant,lieutenants
military title,general,generals
military title,commander,commanders
month,january,
month,february,
month,march,
month,april,
musical instrument,violin,violins
musical instrument,guitar,guitars
musical instrument,drums,
musical instrument,piano,pianos
negative personal quality,selfish,
negative personal quality,angry,
negative personal quality,annoying,
negative personal quality,sad,
part of a boat,sail,sails
part of a boat,deck,decks
part of a boat,stern,sterns
part of a boat,hull,hulls
part of a building,window,windows
part of a building,door,doors
part of a building,roof,roofs
part of a building,wall,walls
part of a tree,leaves,
part of a tree,branch,branches
part of a tree,roots,
part of a tree,trunk,
part of the body,legs,
part of the body,arm,arms
part of the body,hands,
part of the body,head,heads
part of the face,nose,noses
part of the face,eyes,
part of the face,eyebrows,
part of the face,mouth,mouths
personal quality,friendly,
personal quality,confident,
personal quality,kind,
personal quality,intelligent,
political system,democracy,
political system,dictatorship,
political system,communism,
political system,conservative,
positive emotion,happy,
positive emotion,joyful,
positive emotion,excited,
positive emotion,cheerful,
prime number,three,
prime number,seven,
prime number,eleven,
prime number,five,
profession,teacher,teachers
profession,doctor,doctors
profession,nurse,nurses
profession,lawyer,lawyers
psychological illness,schizophrenia,
psychological illness,depression,
psychological illness,anxiety,
psychological illness,ocd,
racket sport,tennis,
racket sport,badminton,
racket sport,squash,
racket sport,lacrosse,
religion,christianity,
religion,buddhism,
religion,islam,
religion,hinduism,
religious building,church,churches
religious building,mosque,mosques
religious building,temple,temples
religious building,synagogue,synagogues
rodent,rat,rats
rodent,mouse,mice
rodent,hamster,hamsters
rodent,cockroach,cockroachs
room in a house,bedroom,bedrooms
room in a house,kitchen,kitchens
room in a house,bathroom,bathrooms
room in a house,attic,attics
royal title,queen,queens
royal title,king,kings
royal title,prince,princes
royal title,princess,princesses
science,physics,
science,biology,
science,chemistry,
science,psychology,
season,winter,
season,summer,
season,autumn,
season,spring,
snake,python,pythons
snake,cobra,cobras
snake,rattlesnake,rattlesnakes
snake,anaconda,anacondas
social gathering,party,parties
social gathering,wedding,weddings
social gathering,birthday,birthdays
social gathering,pub,pubs
social relationship,friend,friends
social relationship,boyfriend,boyfriends
social relationship,girlfriend,girlfriends
social relationship,colleague,colleagues
spice,cumin,
spice,paprika,
spice,pepper,
spice,chilli,
sport,football,
sport,basketball,
sport,rugby,
sport,swimming,
statistical term,mean,
statistical term,median,
statistical term,mode,
statistical term,significance,
stinging insect,bee,bees
stinging insect,wasp,wasps
stinging insect,mosquito,mosquitoes
stinging insect,scorpion,scorpions
string instrument,violin,violins
string instrument,guitar,guitars
string instrument,cello,cellos
string instrument,viola,violas
supernatural being,ghost,ghosts
supernatural being,vampire,vampires
supernatural being,werewolf,werewolves
supernatural being,zombie,zombies
three-dimensional shape,cube,cubes
three-dimensional shape,sphere,spheres
three-dimensional shape,cuboid,cuboids
three-dimensional shape,pyramid,pyramids
tree,oak,oaks
tree,pine,pines
tree,willow,willows
tree,sycamore,sycamores
two-dimensional shape,square,squares
two-dimensional shape,triangle,triangles
two-dimensional shape,circle,circles
two-dimensional shape,pentagon,pentagons
two-wheeled vehicle,bicycle,bicycles
two-wheeled vehicle,motorbike,motorbikes
two-wheeled vehicle,scooter,scooters
two-wheeled vehicle,moped,mopeds
type of word,noun,nouns
type of word,adjective,adjectives
type of word,verb,verbs
type of word,adverb,adverbs
unit of length,centimetre,centimetres
unit of length,metre,metres
unit of length,foot,feet
unit of length,millimetre,millimetres
unit of time,hours,
unit of time,seconds,
unit of time,minutes,
unit of time,days,
unit of weight,kilogram,kilograms
unit of weight,pound,pounds
unit of weight,gram,grams
unit of weight,ounce,ounces
vehicle,car,cars
vehicle,motorbike,motorbikes
vehicle,plane,planes
vehicle,lorry,lorries
violent crime,murder,murders
violent crime,rape,
violent crime,assault,
violent crime,stabbing,stabbings
water bird,duck,ducks
water bird,swan,swans
water bird,pelican,pelicans
water bird,penguin,penguins
water sport,swimming,
water sport,sailing,
water sport,diving,
water sport,surfing,
weather,rainy,
weather,sunny,
weather,windy,
weather,cloudy,
wind instrument,flute,flutes
wind instrument,clarinet,clarinets
wind instrument,oboe,oboes
wind instrument,recorder,recorders
winter sport,skiing,
winter sport,snowboarding,
winter sport,bobsleigh,
winter sport,curling,
"""


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def nanmean(xs):
    xs = [float(x) for x in xs if x == x and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else float("nan")


# ------------------------------------------------------------------------------------------------------ statistics
def _t_crit(df):
    try:
        from scipy import stats
        return float(stats.t.ppf(0.975, df))
    except ImportError:  # Cornish-Fisher expansion around the normal quantile
        z = 1.959964
        return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)


def _t_p(t, df, alternative):
    try:
        from scipy import stats
        if alternative == "greater":
            return float(stats.t.sf(t, df))
        return float(2 * stats.t.sf(abs(t), df))
    except ImportError:
        p = 0.5 * math.erfc(t / math.sqrt(2)) if alternative == "greater" else math.erfc(abs(t) / math.sqrt(2))
        return float(p)


def describe(values, alternative="two-sided"):
    """Mean, 95% t interval and t-test against 0 across categories."""
    v = [float(x) for x in values if x == x and math.isfinite(x)]
    n = len(v)
    if n == 0:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), p=float("nan"), n=0)
    m = sum(v) / n
    if n < 2:
        return dict(mean=m, lo=float("nan"), hi=float("nan"), p=float("nan"), n=n)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1))
    se = sd / math.sqrt(n)
    half = _t_crit(n - 1) * se
    p = _t_p(m / se, n - 1, alternative) if se > 0 else float("nan")
    return dict(mean=m, lo=m - half, hi=m + half, p=p, n=n)


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: (pvals[i] != pvals[i], pvals[i]))
    adj, running = [float("nan")] * len(pvals), 0.0
    m = sum(p == p for p in pvals)
    for rank, i in enumerate(order):
        if pvals[i] != pvals[i]:
            continue
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


# ------------------------------------------------------------------------------------------------------- the model
def find_layers(model):
    """The decoder blocks: the biggest ModuleList with one entry per layer (works through multimodal wrappers)."""
    try:
        n = model.config.get_text_config().num_hidden_layers
    except AttributeError:
        n = model.config.num_hidden_layers
    lists = [m for m in model.modules() if isinstance(m, torch.nn.ModuleList) and len(m) == n]
    if not lists:
        raise RuntimeError("could not find the decoder layers")
    return max(lists, key=lambda m: sum(p.numel() for p in m.parameters()))


def find_final_norm(model, layers):
    for module in model.modules():
        if getattr(module, "layers", None) is layers and hasattr(module, "norm"):
            return module.norm
    raise RuntimeError("could not find the final norm")


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


class Tok:
    """Tokenizer-side helpers (enough for --check-stimuli without loading the model)."""

    def __init__(self, name):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        probe = self.render([{"role": "user", "content": "PROBE"}])
        self.gen_prefix = probe[probe.rindex("PROBE") + len("PROBE"):]  # e.g. "<end_of_turn>\n<start_of_turn>model\n"
        self.prefix_ids = self.tok.encode(self.gen_prefix, add_special_tokens=False)

    def render(self, messages):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)

    def form_ids(self, form):
        """The tokens the model would emit to start its answer with `form`."""
        ids = self.tok.encode(self.gen_prefix + form, add_special_tokens=False)
        if ids[:len(self.prefix_ids)] == self.prefix_ids and len(ids) > len(self.prefix_ids):
            return ids[len(self.prefix_ids):]
        return self.tok.encode(form, add_special_tokens=False)

    def first_token(self, form):
        return self.form_ids(form)[0]

    def n_tokens(self, form):
        return len(self.form_ids(form))


class LM(Tok):
    def __init__(self, name, dtype, batch_size):
        super().__init__(name)
        gpus = torch.cuda.device_count()
        device_map = "auto" if gpus > 1 else ("cuda" if gpus == 1 else "cpu")
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map=device_map).eval()
        self.layers = find_layers(self.model)
        self.n_layers = len(self.layers)
        text_cfg = self.model.config.get_text_config()
        self.hidden_size = text_cfg.hidden_size
        self.softcap = getattr(text_cfg, "final_logit_softcapping", None)
        self.final_norm = find_final_norm(self.model, self.layers)
        self.unembed = self.model.get_output_embeddings().weight  # [vocab, d]
        self.device = self.model.get_input_embeddings().weight.device
        self.bs = batch_size

    def encode(self, texts, t0_chars):
        """Left-padded batch, plus each row's first injected token: the one holding character t0_chars[i]."""
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False,
                       return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")
        hit = enc["attention_mask"].bool() & (offsets[..., 1] > torch.tensor(t0_chars)[:, None])
        return enc.to(self.device), hit.float().argmax(1).to(self.device)


@torch.no_grad()
def forward(lm, enc, t0, inject=None, add=None, edit=None, ref_layers=()):
    """One forward pass. Returns last-position logits [b, vocab], the residual stream at the last position after every
    layer [b, L, d] (float32), and full-sequence residuals at `ref_layers` (for a later edit pass).
      inject / add = (layer, vectors [b, d]): added after `layer` at every position from the row's first injected token
      edit = dict(layers, ref {layer: [b, n, d]}, basis(layer) -> [b, d, k] or [d, k], mode keep|remove, mask [b, n]):
             the change relative to `ref` is restricted to (keep) or stripped of (remove) the basis' span"""
    n = enc["input_ids"].shape[1]
    after = (torch.arange(n, device=lm.device)[None] >= t0[:, None])[..., None]
    last, refs, handles = {}, {}, []
    edit_layers = set(edit["layers"]) if edit else set()

    def make_hook(layer):
        def hook(module, inputs, output):
            h = _hidden(output)
            for op in (inject, add):
                if op is not None and op[0] == layer:
                    h += (after.to(h.device) * op[1].to(h.device, torch.float32)[:, None, :]).to(h.dtype)
            if layer in edit_layers:
                ref = edit["ref"][layer].float()
                hf = h.float()
                d = hf - ref
                B = edit["basis"](layer).to(h.device)
                if B.dim() == 2:
                    proj = (d @ B) @ B.T
                else:
                    proj = torch.einsum("bnk,bdk->bnd", torch.einsum("bnd,bdk->bnk", d, B), B)
                new = ref + proj if edit["mode"] == "keep" else hf - proj
                h.copy_(torch.where(edit["mask"].to(h.device)[..., None], new, hf).to(h.dtype))
            if layer in ref_layers:
                refs[layer] = h.detach().clone()
            last[layer] = h[:, -1].float().to(lm.device)
            return output
        return hook

    for layer in range(lm.n_layers):
        handles.append(lm.layers[layer].register_forward_hook(make_hook(layer)))
    try:
        try:
            logits = lm.model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        except TypeError:
            logits = lm.model(**enc, use_cache=False).logits[:, -1].float()
    finally:
        for h in handles:
            h.remove()
    return logits, torch.stack([last[l] for l in range(lm.n_layers)], 1), refs


def lens_scores(lm, states, tok_idx, tok_mask):
    """Logit lens: for each layer, the log-probability mass (up to a constant) of each option's first tokens."""
    dev = lm.unembed.device
    W = lm.unembed[tok_idx.to(dev)].float()  # [b, 4, T, d]
    hn = lm.final_norm(states.to(dev, lm.unembed.dtype)).float()  # [b, L, d]
    logits = torch.einsum("bld,bctd->blct", hn, W)
    if lm.softcap:
        logits = lm.softcap * torch.tanh(logits / lm.softcap)
    return torch.logsumexp(logits.masked_fill(~tok_mask.to(dev)[:, None], float("-inf")), -1)  # [b, L, 4]


# --------------------------------------------------------------------------------------------------------- stimuli
def surface_forms(word, plural):
    """Singular and plural, as written, lowercase and capitalised, with and without a leading space."""
    out = set()
    for f in filter(None, (word, plural)):
        for v in (f, f.lower(), f[:1].upper() + f[1:]):
            out |= {v, " " + v}
    return sorted(out)


class Stimuli:
    def __init__(self, tok, text, max_categories=None):
        rows = list(csv.DictReader(io.StringIO(text.strip())))
        groups = {}
        for r in rows:
            groups.setdefault(r["category"].strip(), []).append((r["concept"].strip(), (r.get("plural") or "").strip()))
        self.names, self.members, self.concepts, self.plurals, self.cat_of = [], [], [], [], []
        for name, members in groups.items():
            if len(members) != 4:
                log(f"skipping category {name!r}: it needs exactly 4 members, it has {len(members)}")
                continue
            k = len(self.names)
            self.names.append(name)
            self.members.append([])
            for word, plural in members:
                self.members[k].append(len(self.concepts))
                self.concepts.append(word)
                self.plurals.append(plural or None)
                self.cat_of.append(k)
        self.cand_tokens = [sorted({tok.first_token(f) for f in surface_forms(w, p)})
                            for w, p in zip(self.concepts, self.plurals)]
        self.multi_token = [[f for f in surface_forms(w, p) if tok.n_tokens(f) > 1]
                            for w, p in zip(self.concepts, self.plurals)]
        # A first token shared by two options (e.g. "sp" for spoon and spatula) is split by a second pass that appends
        # it and reads the next token: self.second[k] = [(shared token, [second tokens of option j] for j in 0..3)].
        self.valid, self.clashes, self.second, self.shared_pairs = [], {}, {}, {}
        unique_tokens = []
        for k, mem in enumerate(self.members):
            sets = [set(self.cand_tokens[i]) for i in mem]
            shared = sorted({t for a in range(4) for b in range(a + 1, 4) for t in sets[a] & sets[b]})
            unique_tokens.append([sorted(s - set(shared)) for s in sets])
            if shared:
                self.shared_pairs[self.names[k]] = tok.tok.convert_ids_to_tokens(shared)
            splits, ok = [], True
            for s in shared:
                seconds = []
                for i in mem:
                    ids = [tok.form_ids(f) for f in surface_forms(self.concepts[i], self.plurals[i])]
                    ids = [x for x in ids if x[0] == s]
                    if any(len(x) == 1 for x in ids):  # the shared token is itself a whole option: not separable
                        ok = False
                    seconds.append({x[1] for x in ids if len(x) > 1})
                if any(seconds[a] & seconds[b] for a in range(4) for b in range(a + 1, 4)):
                    ok = False
                splits.append((s, seconds))
            if ok:
                self.valid.append(k)
                if splits:
                    self.second[k] = splits
            else:
                self.clashes[self.names[k]] = self.shared_pairs[self.names[k]]
        if max_categories:
            self.valid = self.valid[:max_categories]

        def table(token_lists):
            T = max(1, max(len(t) for ts in token_lists for t in ts))
            idx = torch.zeros(len(self.names), 4, T, dtype=torch.long)
            mask = torch.zeros(len(self.names), 4, T, dtype=torch.bool)
            for k, ts in enumerate(token_lists):
                for j, t in enumerate(ts):
                    idx[k, j, :len(t)], mask[k, j, :len(t)] = torch.tensor(t, dtype=torch.long), True
            return idx, mask
        self.tok_idx, self.tok_mask = table(unique_tokens)  # probabilities: shared tokens handled by the second pass
        self.lens_idx, self.lens_mask = table([[self.cand_tokens[i] for i in mem] for mem in self.members])

    def about(self, i):
        return self.plurals[i] or self.concepts[i]

    def position(self, i):
        return self.members[self.cat_of[i]].index(i)


def build_prompt(tok, stim, k, task, order, hint=None, mention=None):
    """The teammate's prompts. Returns the text and the character just before "Trial", where injection starts."""
    mem = stim.members[k]
    options = ", ".join(stim.concepts[mem[(order + j) % 4]] for j in range(4))
    noun = NOUNS.get(stim.names[k], stim.names[k])
    trial = (CHOICE.format(category=noun, options=options)
             + RULES[task].format(category=noun, concept=stim.concepts[hint] if hint is not None else ""))
    note = MENTION.format(about=stim.about(mention)) if mention is not None else None
    if task == "ind":
        messages = [{"role": "user", "content": (note + "\n\n" if note else "") + trial}]
    else:
        opener = "Ok, let's get started." + (" " + note if note else "")
        messages = [{"role": "user", "content": PREAMBLE}, {"role": "assistant", "content": "Ok."},
                    {"role": "user", "content": opener + "\n\n" + trial}]
    text = tok.render(messages)
    return text, text.rindex("Trial 1:") - 1


def make_items(stim, orders):
    """One item per (concept, task, option order): the unit the PD estimates are built from."""
    return [(i, k, t, o) for k in stim.valid for i in stim.members[k] for t in TASKS for o in range(orders)]


# ------------------------------------------------------------------------------------------------- vectors & bases
@torch.no_grad()
def concept_vectors(lm, abouts):
    """The teammate's recipe: residual at the token before the reply to "Tell me about {concept}" (pluralised for
    countable nouns), minus the mean over 100 baseline words. All layers: [n, L, d]."""
    def acts(words):
        out = []
        for s in range(0, len(words), lm.bs):
            texts = [lm.render([{"role": "user", "content": f"Tell me about {w}"}]) for w in words[s:s + lm.bs]]
            enc, t0 = lm.encode(texts, [0] * len(texts))
            out.append(forward(lm, enc, t0)[1].cpu())
        return torch.cat(out)
    baseline = acts([w.lower() for w in BASELINE_WORDS]).mean(0)
    return acts(abouts) - baseline


def orth(cols, tol=1e-4):
    """Orthonormal basis [d, r] for the span of the columns of cols [d, k]."""
    U, S, _ = torch.linalg.svd(F.normalize(cols.float(), dim=0), full_matrices=False)
    return U[:, S > tol * S[0]]


class Bases:
    """Content subspaces: the injected direction, the concept vector at the layer, and the first-token unembedding
    directions, for one concept ('own') or all four options of a category ('content'). 'random' has the same rank."""

    def __init__(self, lm, stim, vecs, inj_layer, device, seed=0):
        self.stim, self.vecs, self.inj, self.device, self.seed = stim, vecs, inj_layer, device, seed
        tokens = sorted({t for ts in stim.cand_tokens for t in ts})
        rows = lm.unembed[torch.tensor(tokens, device=lm.unembed.device)].float().to(device)
        self.unembed = {t: rows[j] for j, t in enumerate(tokens)}
        self.cache = {}

    def _cols(self, i, layer):
        cols = [self.vecs[i, self.inj].to(self.device), self.vecs[i, layer].to(self.device)]
        return cols + [self.unembed[t] for t in self.stim.cand_tokens[i]]

    def own(self, i, layer):
        key = ("own", i, layer)
        if key not in self.cache:
            self.cache[key] = orth(torch.stack(self._cols(i, layer), 1))
        return self.cache[key]

    def content(self, k, layer):
        key = ("content", k, layer)
        if key not in self.cache:
            self.cache[key] = orth(torch.stack([c for i in self.stim.members[k] for c in self._cols(i, layer)], 1))
        return self.cache[key]

    def random(self, k, layer):
        key = ("random", k, layer)
        if key not in self.cache:
            g = torch.Generator().manual_seed(self.seed * 100003 + k * 1009 + layer)
            r = self.content(k, layer).shape[1]
            self.cache[key] = torch.linalg.qr(torch.randn(self.vecs.shape[-1], r, generator=g))[0].to(self.device)
        return self.cache[key]

    def stacked(self, kind, cats, layer):
        bs = [getattr(self, kind)(k, layer) for k in cats]
        out = torch.zeros(len(bs), bs[0].shape[0], max(b.shape[1] for b in bs), device=self.device)
        for j, b in enumerate(bs):
            out[j, :, :b.shape[1]] = b
        return out


def random_unit(d, seed, avoid=()):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(d, generator=g)
    for a in avoid:
        a = F.normalize(a.float(), dim=0)
        v = v - (v @ a) * a
    return F.normalize(v, dim=0)


# ----------------------------------------------------------------------------------------------------- run engine
def run_group(lm, stim, items, conds, inj_vec, inj_layer, bases=None, accumulate=None, share_unsteered=True):
    """Run several conditions that share alpha and mention over all items, batch by batch (one shared reference pass
    when any condition edits). Returns {name: (probs [n_items, 4], lens [n_items, L, 4])}.
    Condition keys: alpha, mention (bool), add (layer, vec [d]), edit (layers, basis, mode, positions), record.
    Groups with the same alpha (> 0) batch identically, so their comparisons are free of bf16 batching noise; with
    share_unsteered=False an unsteered run batches like the steered ones too (instead of sharing prompts)."""
    first = next(iter(conds.values()))
    alpha, mention = first["alpha"], first.get("mention", False)
    assert all(c["alpha"] == alpha and c.get("mention", False) == mention for c in conds.values())
    keys, item_key = {}, []
    for i, k, t, o in items:
        per_concept = alpha > 0 or not share_unsteered
        key = (k, t, o, i if per_concept else None, i if mention else None, i if t == "expexc" else None)
        item_key.append(keys.setdefault(key, len(keys)))
    key_list = list(keys)
    prompts = [build_prompt(lm, stim, k, t, o, hint=h, mention=m) for k, t, o, _, m, h in key_list]
    order = sorted(range(len(key_list)), key=lambda j: len(prompts[j][0]))
    out = {name: (torch.zeros(len(key_list), 4), torch.zeros(len(key_list), lm.n_layers, 4)) for name in conds}
    any_edit = any(c.get("edit") for c in conds.values())
    edit_layers = sorted({l for c in conds.values() if c.get("edit") for l in c["edit"]["layers"]})
    t_start = time.time()
    for s in range(0, len(order), lm.bs):
        idx = order[s:s + lm.bs]
        enc, t0 = lm.encode([prompts[j][0] for j in idx], [prompts[j][1] for j in idx])
        cats = [key_list[j][0] for j in idx]
        tok_idx, tok_mask = stim.tok_idx[cats].to(lm.device), stim.tok_mask[cats].to(lm.device)
        inject = None
        if alpha > 0:
            inject = (inj_layer, torch.stack([alpha * inj_vec[key_list[j][3]] for j in idx]).to(lm.device))
        n = enc["input_ids"].shape[1]
        # Second pass for options that share a first token: the same prompt plus that token, same interventions.
        ext = [(r, s, seconds) for r, k in enumerate(cats) for s, seconds in stim.second.get(k, [])]
        if ext:
            rows = torch.tensor([r for r, _, _ in ext], device=lm.device)
            enc2 = dict(input_ids=torch.cat([enc["input_ids"][rows], torch.tensor([[s] for _, s, _ in ext],
                                                                                  device=lm.device)], 1),
                        attention_mask=torch.cat([enc["attention_mask"][rows],
                                                  torch.ones(len(ext), 1, dtype=enc["attention_mask"].dtype,
                                                             device=lm.device)], 1))
            t02, cats2 = t0[rows], [cats[r] for r, _, _ in ext]
        refs = forward(lm, enc, t0, ref_layers=edit_layers)[2] if any_edit else None
        refs2 = forward(lm, enc2, t02, ref_layers=edit_layers)[2] if any_edit and ext else None

        def masks(length, starts, count):
            pos = torch.arange(length, device=lm.device)[None]
            # 'answer' = the answer token and, in the second pass, the appended response token
            return {"all": pos >= starts[:, None], "answer": (pos >= n - 1).expand(count, length)}

        def edit_spec(e, ref, cats_, mask):
            basis = e["basis"]
            if isinstance(basis, str):
                basis = (lambda kind: lambda layer: bases.stacked(kind, cats_, layer))(basis)
            return dict(layers=e["layers"], ref=ref, basis=basis, mode=e["mode"], mask=mask[e["positions"]])

        for name, cond in conds.items():
            add = None
            if cond.get("add"):
                layer, vec = cond["add"]
                add = (layer, vec[None].expand(len(idx), -1))
            edit = edit_spec(cond["edit"], refs, cats, masks(n, t0, len(idx))) if cond.get("edit") else None
            logits, states, _ = forward(lm, enc, t0, inject=inject, add=add, edit=edit)
            probs = logits.softmax(-1)
            ti, tm = tok_idx.to(probs.device), tok_mask.to(probs.device)
            P = (probs.gather(1, ti.flatten(1)).view(ti.shape) * tm).sum(-1)
            if ext:
                inject2 = (inject[0], inject[1][rows]) if inject is not None else None
                add2 = (add[0], add[1][:1].expand(len(ext), -1)) if add is not None else None
                edit2 = (edit_spec(cond["edit"], refs2, cats2, masks(n + 1, t02, len(ext)))
                         if cond.get("edit") else None)
                probs2 = forward(lm, enc2, t02, inject=inject2, add=add2, edit=edit2)[0].softmax(-1)
                for e_, (r, s, seconds) in enumerate(ext):
                    for j, sec in enumerate(seconds):
                        if sec:
                            P[r, j] += probs[r, s] * probs2[e_, sorted(sec)].sum()
            out[name][0][idx] = P.cpu()
            out[name][1][idx] = lens_scores(lm, states, stim.lens_idx[cats], stim.lens_mask[cats]).cpu()
            if accumulate is not None and cond.get("record"):
                accumulate([key_list[j] for j in idx], states.cpu())
        done = s + len(idx)
        if s == 0 or done == len(order) or (s // lm.bs) % 25 == 0:
            rate = (time.time() - t_start) / done
            log(f"    {done}/{len(order)} prompts x {len(conds)} condition(s), "
                f"~{rate * (len(order) - done) / 60:.1f} min left")
    return {name: (P[item_key], L[item_key]) for name, (P, L) in out.items()}


# --------------------------------------------------------------------------------------------------- PD estimates
def estimates(P, items, stim):
    """The teammate's estimators per concept (Eqs. 3-4), M per category (Eq. 5), other parameters averaged per
    category. P [n_items, 4]: probabilities of the four options in the category's canonical order."""
    sums, counts = {}, {}
    for row, (i, k, t, o) in zip(P.tolist(), items):
        acc = sums.setdefault((i, t), [0.0] * 4)
        for j in range(4):
            acc[j] += row[j]
        counts[(i, t)] = counts.get((i, t), 0) + 1
    per_cat = {}
    for k in sorted({it[1] for it in items}):
        num = den = 0.0
        vals = {key: [] for key in ("A", "C", "D", "Ind", "Inc", "Exc", "Mc")}
        for i in stim.members[k]:
            j = stim.position(i)
            px, pv = {}, {}
            for t in TASKS:
                s = sums[(i, t)]
                pv[t] = sum(s) / counts[(i, t)]
                px[t] = s[j] / sum(s) if sum(s) > 0 else float("nan")
            C = px["expexc"]
            # When the model nearly always emits the hinted concept (1 - C ~ 0), M is undefined, not huge.
            M_i = (px["inc"] - px["exc"]) / (1 - C) if 1 - C > 0.01 else float("nan")
            A_i = (px["exc"] - M_i * C) / (1 - M_i) if M_i == M_i and 1 - M_i > 0.01 else float("nan")
            num += px["inc"] - px["exc"]
            den += 1 - C
            for key, v in (("A", A_i), ("C", C), ("D", 1 - sum(pv.values()) / 4), ("Ind", px["ind"]),
                           ("Inc", px["inc"]), ("Exc", px["exc"]), ("Mc", M_i)):
                vals[key].append(v)
        per_cat[k] = dict(M=num / den if den > 0.01 * len(stim.members[k]) else float("nan"),
                          **{key: nanmean(v) for key, v in vals.items()})
    return per_cat


def summary_row(per_cat):
    out = {key: describe([d[key] for d in per_cat.values()]) for key in ("M", "A", "C", "D", "Ind", "Inc", "Exc")}
    out["M"] = describe([d["M"] for d in per_cat.values()], alternative="greater")
    return out


def compare(a, b, keys=("M", "A", "C", "D", "Ind")):
    """Paired difference a - b across categories."""
    shared = [k for k in a if k in b]
    return {key: describe([a[k][key] - b[k][key] for k in shared]) for key in keys}


def fmt(d, digits=3):
    if d is None or d["mean"] != d["mean"]:
        return "n/a"
    s = f"{d['mean']:.{digits}f}"
    if d["lo"] == d["lo"]:
        s += f" [{d['lo']:.{digits}f}, {d['hi']:.{digits}f}]"
    return s


def pfmt(p):
    return "n/a" if p != p else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def cached(path, config, compute):
    if path.exists():
        obj = torch.load(path, weights_only=False)
        if obj.get("config") == config:
            log(f"loaded cached {path.name}")
            return obj
        log(f"{path.name} was made with other settings; recomputing")
    obj = compute()
    obj["config"] = config
    torch.save(obj, path)
    return obj


# ---------------------------------------------------------------------------------------------- stage 0: PD grid
def run_stage0(lm, stim, items, grid, alpha_ref, orders, inj_vec, inj_layer):
    """Answer-token states are kept per concept for the unsteered run too, batched exactly like the alpha_ref run, so
    experiment 1's injected-minus-unsteered differences contain no batching noise."""
    N = len(stim.concepts)
    H_inj = torch.zeros(N, len(RECORD_TASKS), lm.n_layers, lm.hidden_size)
    H_base = torch.zeros(N, len(RECORD_TASKS), lm.n_layers, lm.hidden_size)
    P, lens = {}, {}
    for alpha in [0.0] + grid:
        def accumulate(keys, states, alpha=alpha):
            for (k, t, o, i, _, _), s in zip(keys, states):
                if t in RECORD_TASKS:
                    (H_base if alpha == 0 else H_inj)[i, RECORD_TASKS.index(t)] += s / orders
        log(f"stage 0: alpha {alpha:g}")
        res = run_group(lm, stim, items, {"plain": dict(alpha=alpha, record=alpha in (0.0, alpha_ref))},
                        inj_vec, inj_layer, accumulate=accumulate, share_unsteered=False)
        P[alpha], lens[alpha] = res["plain"]
        row = summary_row(estimates(P[alpha], items, stim))
        log(f"  alpha {alpha:g}: M {fmt(row['M'])}  A {row['A']['mean']:.3f}  Ind {row['Ind']['mean']:.3f}  "
            f"C {row['C']['mean']:.3f}  D {row['D']['mean']:.3f}")
    return dict(P=P, lens=lens, H_inj=H_inj, H_base=H_base)


# -------------------------------------------------------------------------------------- experiment 1: activation map
def item_pref(lens, items, stim):
    """Per (concept, task): logit-lens preference for the injected option over the other three, averaged over orders.
    lens [n_items, L, 4] -> dict (i, t) -> [L]."""
    acc, cnt = {}, {}
    for row, (i, k, t, o) in zip(lens, items):
        j = stim.position(i)
        others = [c for c in range(4) if c != j]
        pref = row[:, j] - row[:, others].mean(1)
        acc[(i, t)] = acc.get((i, t), 0) + pref
        cnt[(i, t)] = cnt.get((i, t), 0) + 1
    return {key: v / cnt[key] for key, v in acc.items()}


def cv_shared_cos(units, cat_ids):
    """Cross-validated sharing: cosine of each unit vector with the mean direction of all OTHER categories, averaged
    per category. ~0 when components are concept-specific; > 0 when a common direction exists."""
    cats = sorted(set(cat_ids))
    cat_ids = torch.tensor(cat_ids)
    sums = {k: units[cat_ids == k].sum(0) for k in cats}
    total = sum(sums.values())
    per_cat = {}
    for k in cats:
        g = F.normalize(total - sums[k], dim=0)
        per_cat[k] = (units[cat_ids == k] @ g).mean().item()
    return per_cat


@torch.no_grad()
def run_exp1(stim, st0, items, alpha_ref, inj_layer, n_layers, bases, device):
    concepts = [i for k in stim.valid for i in stim.members[k]]
    cat_ids = [stim.cat_of[i] for i in concepts]
    pref_ref, pref_zero = item_pref(st0["lens"][alpha_ref], items, stim), item_pref(st0["lens"][0.0], items, stim)
    rows, directions = [], {}
    for layer in range(n_layers):
        row = dict(layer=layer)
        # Logit-lens readout of the PD subtraction (available at every layer).
        ctrl, auto = {}, {}
        for i, k in zip(concepts, cat_ids):
            d = {t: pref_ref[(i, t)][layer] - pref_zero[(i, t)][layer] for t in RECORD_TASKS}
            ctrl.setdefault(k, []).append((d["inc"] - d["exc"]).item())
            auto.setdefault(k, []).append(d["ind"].item())
        row["readout_control"] = describe([nanmean(v) for v in ctrl.values()])
        row["readout_automatic"] = describe([nanmean(v) for v in auto.values()])
        # At the injection layer itself the control part is exactly zero (the same vector is added in both tasks), so
        # its composition is undefined; downstream processing starts one layer later.
        if layer > inj_layer:
            Hi = st0["H_inj"][:, :, layer][concepts].to(device)  # slice the layer first: avoids copying all layers
            Hb = st0["H_base"][:, :, layer][concepts].to(device)
            e = Hi - Hb  # injection effect per task [N, 3, d]
            c = e[:, 0] - e[:, 1]  # control part (PD subtraction)
            main = (e[:, 0] + e[:, 1]) / 2  # injection effect common to inclusion and exclusion
            a = e[:, 2]  # automatic part (indirect task)
            size, f_own, f_oth, f_own_a, f_oth_a = {}, {}, {}, {}, {}
            rest = {name: [] for name in ("control", "main", "automatic")}
            for n, (i, k) in enumerate(zip(concepts, cat_ids)):
                Bo, Bc = bases.own(i, layer), bases.content(k, layer)
                for name, v, fo, fc in (("control", c[n], f_own, f_oth), ("automatic", a[n], f_own_a, f_oth_a)):
                    sq = (v @ v).clamp_min(1e-12)
                    own = ((Bo.T @ v) ** 2).sum() / sq
                    cat = ((Bc.T @ v) ** 2).sum() / sq
                    fo.setdefault(k, []).append(own.item())
                    fc.setdefault(k, []).append((cat - own).clamp_min(0).item())
                size.setdefault(k, []).append((c[n].norm() / main[n].norm().clamp_min(1e-12)).item())
                for name, v in (("control", c[n]), ("main", main[n]), ("automatic", a[n])):
                    rest[name].append(v - Bc @ (Bc.T @ v))
            row["control_size_vs_injection_effect"] = describe([nanmean(v) for v in size.values()])
            row["control_frac_own"] = describe([nanmean(v) for v in f_own.values()])
            row["control_frac_other_options"] = describe([nanmean(v) for v in f_oth.values()])
            row["control_frac_rest"] = describe([1 - nanmean(f_own[k]) - nanmean(f_oth[k]) for k in f_own])
            row["automatic_frac_own"] = describe([nanmean(v) for v in f_own_a.values()])
            row["automatic_frac_rest"] = describe([1 - nanmean(f_own_a[k]) - nanmean(f_oth_a[k]) for k in f_own_a])
            directions[layer] = {}
            for name, vs in rest.items():
                R = torch.stack(vs)
                units = F.normalize(R, dim=1)
                row[f"shared_{name}"] = describe(list(cv_shared_cos(units.cpu(), cat_ids).values()))
                directions[layer][name] = F.normalize(units.sum(0), dim=0).cpu()
            m, g = directions[layer]["main"].to(device), directions[layer]["control"].to(device)
            row["sigma_m"] = (main @ m).mean().item()  # natural size of the shared injection signal at alpha_ref
            row["sigma_g"] = (c @ g).mean().item()
            row["cos_m_g"] = (m @ g).item()
        rows.append(row)
        if layer > inj_layer and (layer - inj_layer - 1) % 4 == 0:
            log(f"  exp1 layer {layer}: control readout {fmt(row['readout_control'], 2)}, control rest fraction "
                f"{fmt(row['control_frac_rest'], 2)}, shared control {fmt(row['shared_control'], 3)}")
    sig = [r for r in rows if r["layer"] >= inj_layer and r["readout_control"]["lo"] > 0]
    emergence = sig[0]["layer"] if sig else None
    window = [r for r in rows if inj_layer < r["layer"] <= inj_layer + 8]
    add_layer = max(window, key=lambda r: r["shared_main"]["mean"])["layer"] if window else inj_layer + 1
    bases.cache = {key: v for key, v in bases.cache.items() if key[0] != "own"}  # free per-concept bases
    return dict(rows=rows, directions=directions, emergence_layer=emergence, add_layer=add_layer)


# -------------------------------------------------------------------------------------------- experiment 2: causal
def run_exp2(lm, stim, items, ex1, args, inj_vec, inj_layer, bases):
    layers = list(range(inj_layer + 1, lm.n_layers))
    dirs = ex1["directions"]
    unit = lambda name: (lambda layer: dirs[layer][name][:, None])
    rand_dirs = {l: random_unit(lm.hidden_size, 7 + l, (dirs[l]["main"], dirs[l]["control"])) for l in layers}
    edits = {
        "content only (all positions)": dict(basis="content", mode="keep", positions="all"),
        "content only (answer token)": dict(basis="content", mode="keep", positions="answer"),
        "content removed": dict(basis="content", mode="remove", positions="all"),
        "random subspace removed": dict(basis="random", mode="remove", positions="all"),
        "shared injection signal m removed": dict(basis=unit("main"), mode="remove", positions="all"),
        "shared control signal g removed": dict(basis=unit("control"), mode="remove", positions="all"),
        "random direction removed": dict(basis=lambda l: rand_dirs[l][:, None], mode="remove", positions="all"),
    }
    log(f"exp 2a/2b-removal: {len(edits)} edit conditions at alpha {args.alpha_ref:g}")
    res = run_group(lm, stim, items, {name: dict(alpha=args.alpha_ref, edit=dict(layers=layers, **e))
                                      for name, e in edits.items()}, inj_vec, inj_layer, bases=bases)
    L = ex1["add_layer"]
    m, sigma = dirs[L]["main"], ex1["rows"][L]["sigma_m"]
    rnd = random_unit(lm.hidden_size, 11, (m,))
    adds = {}
    for beta in args.betas:
        adds[f"weak + m x{beta:g}"] = dict(alpha=args.alpha_weak, add=(L, beta * sigma * m))
        adds[f"weak + random x{beta:g}"] = dict(alpha=args.alpha_weak, add=(L, beta * sigma * rnd))
    log(f"exp 2b gate: shared injection signal m added at layer {L} (natural size {sigma:.1f}) to alpha "
        f"{args.alpha_weak:g} injections")
    res.update(run_group(lm, stim, items, adds, inj_vec, inj_layer))
    return {"P": {name: P for name, (P, _) in res.items()}, "add_layer": L, "sigma_m": sigma}


# ------------------------------------------------------------------------------------------- experiment 3: source
def run_exp3_mention(lm, stim, items, orders, inj_vec, inj_layer):
    H = torch.zeros(len(stim.concepts), len(RECORD_TASKS), lm.n_layers, lm.hidden_size)

    def accumulate(keys, states):
        for (k, t, o, _, men, _), s in zip(keys, states):
            if t in RECORD_TASKS:
                H[men, RECORD_TASKS.index(t)] += s / orders
    log("exp 3: concept mentioned, nothing injected")
    res = run_group(lm, stim, items, {"mention": dict(alpha=0.0, mention=True, record=True)}, inj_vec, inj_layer,
                    accumulate=accumulate)
    return {"P": res["mention"][0], "H_mention": H}


@torch.no_grad()
def source_directions(stim, st0, ex3, ex1, inj_layer, n_layers, bases, device):
    """Shared content-free part of the mention effect (q) per layer, its overlap with the injection signal (m), and
    the injection-specific remainder t = m minus its q component (candidate 'this was injected' tag)."""
    concepts = [i for k in stim.valid for i in stim.members[k]]
    cat_ids = [stim.cat_of[i] for i in concepts]
    rows, tags = [], {}
    for layer in range(inj_layer + 1, n_layers):
        Hm = ex3["H_mention"][:, :2, layer][concepts].mean(1).to(device)
        Hb = st0["H_base"][:, :2, layer][concepts].mean(1).to(device)
        eff = Hm - Hb
        rest = torch.stack([v - bases.content(k, layer) @ (bases.content(k, layer).T @ v)
                            for v, k in zip(eff, cat_ids)])
        units = F.normalize(rest, dim=1)
        q = F.normalize(units.sum(0), dim=0)
        m = ex1["directions"][layer]["main"].to(device)
        t = F.normalize(m - (m @ q) * q, dim=0)
        tags[layer] = t.cpu()
        rows.append(dict(layer=layer, cos_m_q=(m @ q).item(),
                         shared_mention=describe(list(cv_shared_cos(units.cpu(), cat_ids).values()))))
    return rows, tags


def run_exp3_transplant(lm, stim, items, ex1, tags, st0, args, inj_vec, inj_layer):
    L = ex1["add_layer"]
    t = tags[L]
    concepts = [i for k in stim.valid for i in stim.members[k]]
    cat_ids = [stim.cat_of[i] for i in concepts]
    main = st0["H_inj"][:, :2, L][concepts].mean(1) - st0["H_base"][:, :2, L][concepts].mean(1)
    sigma = (main @ t).mean().item()
    if sigma < 0:  # orient the tag along the injection effect
        t, sigma = -t, -sigma
    rnd = random_unit(lm.hidden_size, 13, (t,))
    conds = {}
    for beta in args.betas:
        conds[f"mention + tag x{beta:g}"] = dict(alpha=0.0, mention=True, add=(L, beta * sigma * t))
        conds[f"mention + random x{beta:g}"] = dict(alpha=0.0, mention=True, add=(L, beta * sigma * rnd))
    log(f"exp 3: injection-specific tag added at layer {L} (natural size {sigma:.1f}) to mention trials")
    res = run_group(lm, stim, items, conds, inj_vec, inj_layer)
    return {"P": {name: P for name, (P, _) in res.items()}, "sigma_t": sigma, "layer": L}


def matched_injection_M(per_alpha, mention_est):
    """Per category: injection M interpolated (piecewise linear across strengths) at the indirect-task probability the
    mention produced. Returns {category: (M_matched, in_range)}."""
    out = {}
    alphas = sorted(per_alpha)
    for k, men in mention_est.items():
        pts = [(per_alpha[a][k]["Ind"], 0.0 if a == 0 else per_alpha[a][k]["M"]) for a in alphas]
        target, val, ok = men["Ind"], None, False
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if min(x0, x1) <= target <= max(x0, x1) and x1 != x0:
                val, ok = y0 + (y1 - y0) * (target - x0) / (x1 - x0), True
                break
        if val is None:
            val = pts[-1][1] if target > max(p[0] for p in pts) else pts[0][1]
        out[k] = (val, ok)
    return out


# ------------------------------------------------------------------------------------------------------- reporting
def plots(out_dir, grid_rows, ex1, cond_rows, inj_layer):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("matplotlib not installed; skipping plots")
        return
    d = out_dir / "plots"
    d.mkdir(exist_ok=True)
    if grid_rows:
        fig, ax = plt.subplots(figsize=(7, 4))
        alphas = [a for a, _ in grid_rows]
        for key, color in (("M", "C0"), ("A", "C1"), ("Ind", "C2"), ("C", "C3"), ("D", "C4")):
            ys = [r[key]["mean"] for _, r in grid_rows]
            ax.plot(alphas, ys, "o-", color=color, label=key)
            ref = [TEAMMATE_TABLE2.get(a, {}).get(key) for a in alphas]
            ax.plot([a for a, r in zip(alphas, ref) if r is not None], [r for r in ref if r is not None], "x--",
                    color=color, alpha=0.5)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("steering strength (x = teammate's Table 2)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(d / "stage0_pd.png", dpi=130)
        plt.close(fig)
    if ex1:
        rows = ex1["rows"]
        fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
        xs = [r["layer"] for r in rows]
        for key, label in (("readout_control", "control (inclusion - exclusion)"), ("readout_automatic", "automatic (indirect)")):
            m = [r[key]["mean"] for r in rows]
            axes[0].plot(xs, m, label=label)
            axes[0].fill_between(xs, [r[key]["lo"] for r in rows], [r[key]["hi"] for r in rows], alpha=0.2)
        axes[0].axhline(0, color="gray", lw=0.8)
        axes[0].set_ylabel("logit-lens shift toward x")
        axes[0].legend(fontsize=8)
        late = [r for r in rows if "control_frac_rest" in r]
        xl = [r["layer"] for r in late]
        for key, label in (("control_frac_own", "control: x's own directions"),
                           ("control_frac_other_options", "control: other options' directions"),
                           ("control_frac_rest", "control: everything else"),
                           ("automatic_frac_rest", "automatic: everything else")):
            axes[1].plot(xl, [r[key]["mean"] for r in late], label=label)
        axes[1].set_ylabel("fraction of squared norm")
        axes[1].legend(fontsize=8)
        for key, label in (("shared_control", "control rest"), ("shared_main", "injection effect rest (m)"),
                           ("shared_automatic", "automatic rest")):
            axes[2].plot(xl, [r[key]["mean"] for r in late], label=label)
        axes[2].axhline(0, color="gray", lw=0.8)
        axes[2].set_ylabel("cross-validated shared cosine")
        axes[2].set_xlabel("layer (answer token)")
        axes[2].legend(fontsize=8)
        for ax in axes:
            ax.axvline(inj_layer, color="red", ls="--", lw=0.8)
        fig.tight_layout()
        fig.savefig(d / "exp1_layers.png", dpi=130)
        plt.close(fig)
    if cond_rows:
        fig, axes = plt.subplots(1, 2, figsize=(12, max(4, 0.35 * len(cond_rows))))
        names = [n for n, _ in cond_rows]
        for ax, key in zip(axes, ("M", "A")):
            means = [r[key]["mean"] for _, r in cond_rows]
            err = [[m - r[key]["lo"] for m, (_, r) in zip(means, cond_rows)],
                   [r[key]["hi"] - m for m, (_, r) in zip(means, cond_rows)]]
            ax.barh(range(len(names)), means, xerr=err, color="C0" if key == "M" else "C1")
            ax.set_yticks(range(len(names)), names if key == "M" else [""] * len(names), fontsize=8)
            ax.axvline(0, color="gray", lw=0.8)
            ax.set_xlabel(f"{key} (mean over categories, 95% CI)")
            ax.invert_yaxis()
        fig.tight_layout()
        fig.savefig(d / "conditions.png", dpi=130)
        plt.close(fig)


def write_report(out, info):
    L = []
    w = L.append
    w(f"# Mechanisms of metacognitive control: `{info['model']}`")
    w("")
    w(f"- Injection at layer {info['inj_layer']} (of {info['n_layers']}), concept vectors scaled to their mean norm; "
      f"{info['n_valid']} categories x 4 concepts, {info['orders']} option orders; stimuli: {info['stimuli']}.")
    if info["clashes"]:
        w(f"- Excluded {len(info['clashes'])} categories whose options share a first token: "
          + "; ".join(f"{c} ({', '.join(v)})" for c, v in info["clashes"].items()))
    w("- Probabilities are first-token probabilities at temperature 1, summed over each option's surface forms "
      "(singular/plural, case, leading space). Options that share a first token are separated by a second pass that "
      "appends the shared token and reads the next-token distribution"
      + (f" ({len(info['split'])} categories: {', '.join(info['split'])})" if info.get("split") else "")
      + ". The teammate scored full words by teacher forcing; this approximates that.")
    w("")
    if info.get("grid"):
        w("## Stage 0: the PD protocol (replication)")
        w("")
        w("| strength | M [95% CI] | p (M>0) | A | indirect | C | D | teammate M / A / indirect |")
        w("|---|---|---|---|---|---|---|---|")
        for a, r in info["grid"]:
            ref = TEAMMATE_TABLE2.get(a)
            w(f"| {a:g} | {fmt(r['M'])} | {pfmt(r['M']['p'])} | {r['A']['mean']:.3f} | {r['Ind']['mean']:.3f} | "
              f"{r['C']['mean']:.3f} | {r['D']['mean']:.3f} | "
              + (f"{ref['M']:.3f} / {ref['A']:.3f} / {ref['Ind']:.3f}" if ref else "") + " |")
        w("")
    ex1 = info.get("exp1")
    if ex1:
        w("## Experiment 1: the PD subtraction inside the model (answer token)")
        w("")
        w(f"- Control first shows up in the logit-lens readout at layer **{ex1['emergence_layer']}** "
          f"(first layer at or after the injection where the 95% CI is above 0).")
        w("")
        w("| layer | control readout | automatic readout | control size / injection effect | control: x's own | "
          "control: other options | control: rest | automatic: rest | shared control rest | shared injection rest (m) |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for r in ex1["rows"]:
            if r["layer"] < info["inj_layer"] - 2 or (r["layer"] - info["inj_layer"]) % 2:
                continue
            g = lambda key, digits=2: fmt(r[key], digits) if key in r else ""
            w(f"| {r['layer']} | {g('readout_control')} | {g('readout_automatic')} | "
              f"{g('control_size_vs_injection_effect')} | {g('control_frac_own')} | {g('control_frac_other_options')} | "
              f"{g('control_frac_rest')} | {g('automatic_frac_rest')} | {g('shared_control', 3)} | {g('shared_main', 3)} |")
        w("")
        w("How to read it:")
        w("- Readouts are 0 before the injection layer by construction; the control readout at the last layer should "
          "have the same sign as M.")
        w("- If control appears within a layer or two of the injection, there is little room for an intermediate step; "
          "if it appears much later, something is computed in between.")
        w("- 'own' + 'other options' near 1: control lives in the options' own concept and token directions (the "
          "first-order account suffices). A large 'rest': control also uses directions outside the options' content.")
        w("- Shared cosine near 0: whatever lies outside the content directions is specific to each concept. Clearly "
          "above 0: a common, concept-independent component, the candidate higher-order signal.")
        w("")
    ex2 = info.get("exp2")
    if ex2:
        w("## Experiment 2: causal tests")
        w("")
        w("| condition | M [95% CI] | change in M vs reference | Holm p | A | change in A | P(x) inclusion | "
          "P(x) exclusion | P(x) indirect | D |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for name, r, ref_name, d, p in ex2:
            w(f"| {name} | {fmt(r['M'])} | {fmt(d['M'])} | {pfmt(p)} | {r['A']['mean']:.3f} | {fmt(d['A'])} | "
              f"{r['Inc']['mean']:.3f} | {r['Exc']['mean']:.3f} | {r['Ind']['mean']:.3f} | {r['D']['mean']:.3f} |")
        w("")
        w("How to read it (reference: plain injection at the same strength). Edits act on every layer after the "
          "injection layer and change only the part of the residual stream that the injection changed:")
        w("- Content only: everything the injection changed outside the four options' concept and token directions is "
          "reset after every layer, so nothing else can persist from layer to layer. A and M unchanged: control needs "
          "no persistent information beyond the options' content (the first-order account suffices). A unchanged but M "
          "lower: control needs information outside those directions; whether it is concept-independent is what the m "
          "and g removals and experiment 3 test.")
        w("- Content only at the answer token: the same, but only at the answer token. M surviving here but not above "
          "means the needed information sits at earlier tokens (e.g. the options) and is read by attention.")
        w("- Content removed: the opposite (only the changes outside the content directions remain). This is not "
          "expected to abolish A, because the layer after the injection has already read the concept and written "
          "features elsewhere; it shows how much those features carry. Random subspace removed (same size) is its "
          "control and should change little.")
        w("- Removing the shared signals m or g: M falling more than with a random direction, with A intact, means "
          "the concept-independent component is used by control. Weak + m: M rising while A does not means the "
          "content-free signal gates control (higher-order flag); weak + random should do neither.")
        w("")
    ex3 = info.get("exp3")
    if ex3:
        w("## Experiment 3: mentioned vs injected")
        w("")
        r = ex3["mention"]
        w(f"- Mention only (no injection): M {fmt(r['M'])} (p {pfmt(r['M']['p'])}), A {r['A']['mean']:.3f}, "
          f"indirect {r['Ind']['mean']:.3f}, C {r['C']['mean']:.3f}, D {r['D']['mean']:.3f}")
        w(f"- Injection matched on the indirect-task probability: M {fmt(ex3['matched'])}; "
          f"mention minus matched injection: {fmt(ex3['diff'])} (p {pfmt(ex3['diff']['p'])}); "
          f"{ex3['in_range']}/{ex3['n']} categories inside the injection range (outside it, the nearest injection "
          f"strength is used, so read the comparison with the injection curve below)")
        w("- Injection curve, indirect-task probability -> M: "
          + "; ".join(f"alpha {a:g}: {r['Ind']['mean']:.2f} -> {r['M']['mean']:.3f}" for a, r in info["grid"]))
        for name, rr, d, p in ex3["transplant"]:
            w(f"- {name}: M {fmt(rr['M'])}, change vs mention only {fmt(d['M'])} (Holm p {pfmt(p)}); "
              f"A change {fmt(d['A'])}")
        w("")
        w("| layer | cos(m, q) | shared mention rest |")
        w("|---|---|---|")
        for row in ex3["layers"][::2]:
            w(f"| {row['layer']} | {row['cos_m_q']:.3f} | {fmt(row['shared_mention'], 3)} |")
        w("")
        w("How to read it:")
        w("- First-order salience ('avoid whatever stands out') predicts M for mentions close to matched injection M. "
          "Source attribution predicts M near 0 for mentions (a mention is not an injection) while A rises.")
        w("- cos(m, q): how much the content-free injection signal resembles what a mention does. The tag is the part "
          "of m not explained by q. If adding it to mention trials raises M (more than a random direction), the model "
          "treats the mentioned concept as injected: a representation of the signal's source that control uses.")
        w("")
    w("## Caveats")
    w("- M is small in Gemma 3 27B (about 0.04-0.08 in the teammate's paper), so effects on M are small; inference "
      "is across categories, as in the paper.")
    w("- Unless --stimuli points to the teammate's list, the words differ from theirs for some categories.")
    w("- One model, one injection layer, one prompt family.")
    (out / "summary.md").write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="unsloth/gemma-3-27b-it")
    ap.add_argument("--stimuli", help="CSV with columns category,concept,plural (default: built-in list)")
    ap.add_argument("--check-stimuli", action="store_true", help="check the word list with the tokenizer and exit")
    ap.add_argument("--layer", type=int, help="injection layer (default 37 for 62-layer models, else the same depth)")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1, 2, 4, 8])
    ap.add_argument("--alpha-ref", type=float, default=2.0, help="strength for experiment 1 and the 2a/2b removals")
    ap.add_argument("--alpha-weak", type=float, default=0.5, help="weak injection for the 2b gate test")
    ap.add_argument("--betas", type=float, nargs="+", default=[1.0], help="added signal, in units of its natural size")
    ap.add_argument("--orders", type=int, default=4, help="cyclic option orders (the paper uses all 4)")
    ap.add_argument("--categories", type=int, help="use only the first N categories")
    ap.add_argument("--stages", nargs="+", default=["0", "1", "2", "3"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--quick", action="store_true", help="tiny settings to check the pipeline")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.quick:
        args.categories, args.orders = args.categories or 5, 2
        args.alphas, args.alpha_ref, args.alpha_weak = [1.0, 4.0], 4.0, 1.0

    stim_text = Path(args.stimuli).read_text() if args.stimuli else DEFAULT_STIMULI
    if args.check_stimuli:
        tok = Tok(args.model)
        stim = Stimuli(tok, stim_text)
        log(f"{len(stim.names)} categories with 4 members; {len(stim.valid)} usable")
        for c, v in stim.shared_pairs.items():
            fate = "EXCLUDED (cannot be separated)" if c in stim.clashes else "split by a second-token pass"
            log(f"  options share first token(s) {v} in {c!r}: {fate}")
        multi = [(stim.concepts[i], f) for i in range(len(stim.concepts)) for f in stim.multi_token[i] if not f.startswith(" ")]
        log(f"  {len(multi)} surface forms span several tokens (scored by their first token), e.g. {multi[:8]}")
        return

    out = Path(args.out or Path("results_pd") / (args.model.replace("/", "__") + ("_quick" if args.quick else "")))
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    t_start = time.time()
    log(f"loading {args.model}")
    lm = LM(args.model, getattr(torch, args.dtype), args.batch_size)
    inj_layer = args.layer if args.layer is not None else round(37 * lm.n_layers / 62)
    stim = Stimuli(lm, stim_text, args.categories)
    items = make_items(stim, args.orders)
    log(f"{lm.n_layers} layers on {lm.device}; injection layer {inj_layer}; {len(stim.valid)} categories usable "
        f"({len(stim.clashes)} excluded for shared first tokens); {len(items)} items per condition")
    if torch.cuda.is_available():
        log(f"GPU memory in use after loading: {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    stim_hash = hashlib.sha1(stim_text.encode()).hexdigest()[:10]
    base = dict(model=args.model, stimuli=stim_hash, categories=args.categories, orders=args.orders, layer=inj_layer)

    vecs = cached(out / "concept_vectors.pt", dict(model=args.model, stimuli=stim_hash),
                  lambda: {"vecs": concept_vectors(lm, [stim.about(i) for i in range(len(stim.concepts))])})["vecs"]
    norms = vecs[:, inj_layer].norm(dim=1)
    inj_vec = (vecs[:, inj_layer] / norms[:, None] * norms.mean()).to(lm.device)
    log(f"concept vectors: mean norm {norms.mean():.1f} at layer {inj_layer}")

    grid = sorted(set(args.alphas) | {args.alpha_ref, args.alpha_weak})
    info = dict(model=args.model, inj_layer=inj_layer, n_layers=lm.n_layers, n_valid=len(stim.valid),
                orders=args.orders, clashes={c: list(v) for c, v in stim.clashes.items()},
                stimuli=args.stimuli or "built-in list (the teammate's 376 words from the Banks & Connell norms)",
                split=sorted(stim.shared_pairs))
    results = dict(config=vars(args), injection_layer=inj_layer)
    cond_rows, csv_rows = [], []

    def record_estimates(name, per_cat):
        for k, d in per_cat.items():
            csv_rows.append(dict(condition=name, category=stim.names[k], **{key: d[key] for key in
                                                                            ("M", "A", "C", "D", "Ind", "Inc", "Exc")}))

    st0 = cached(out / "stage0.pt", dict(base, grid=grid, alpha_ref=args.alpha_ref, base_states="per concept"),
                 lambda: run_stage0(lm, stim, items, grid, args.alpha_ref, args.orders, inj_vec, inj_layer))
    per_alpha = {a: estimates(st0["P"][a], items, stim) for a in st0["P"]}
    for a, pc in per_alpha.items():
        record_estimates(f"injection alpha {a:g}", pc)
    info["grid"] = [(a, summary_row(per_alpha[a])) for a in grid]
    results["stage0"] = {f"{a:g}": r for a, r in info["grid"]}

    bases = Bases(lm, stim, vecs, inj_layer, lm.device, args.seed)
    ex1 = None
    if any(s in args.stages for s in ("1", "2", "3")):
        log("experiment 1: activation map")
        ex1 = run_exp1(stim, st0, items, args.alpha_ref, inj_layer, lm.n_layers, bases, lm.device)
        info["exp1"] = ex1
        results["exp1"] = dict(rows=ex1["rows"], emergence_layer=ex1["emergence_layer"], add_layer=ex1["add_layer"])
        torch.save({"directions": ex1["directions"], "add_layer": ex1["add_layer"], "injection_layer": inj_layer},
                   out / "pd_directions.pt")

    if "2" in args.stages:
        ex2 = cached(out / "exp2.pt", dict(base, alpha_ref=args.alpha_ref, alpha_weak=args.alpha_weak, betas=args.betas),
                     lambda: run_exp2(lm, stim, items, ex1, args, inj_vec, inj_layer, bases))
        rows, pvals = [], []
        for name, P in ex2["P"].items():
            pc = estimates(P, items, stim)
            record_estimates(name, pc)
            ref = args.alpha_weak if name.startswith("weak") else args.alpha_ref
            d = compare(pc, per_alpha[ref])
            rows.append([name, summary_row(pc), ref, d])
            pvals.append(d["M"]["p"])
        info["exp2"] = [(f"{n} (ref: plain alpha {ref:g})", r, ref, d, p) for (n, r, ref, d), p in zip(rows, holm(pvals))]
        cond_rows += [(f"plain alpha {args.alpha_ref:g}", summary_row(per_alpha[args.alpha_ref])),
                      (f"plain alpha {args.alpha_weak:g}", summary_row(per_alpha[args.alpha_weak]))]
        cond_rows += [(n, r) for n, r, _, _ in rows]
        results["exp2"] = {n: dict(summary=r, vs_reference=d) for n, r, _, d in rows}

    if "3" in args.stages:
        ex3m = cached(out / "exp3_mention.pt", base, lambda: run_exp3_mention(lm, stim, items, args.orders, inj_vec,
                                                                                inj_layer))
        men = estimates(ex3m["P"], items, stim)
        record_estimates("mention", men)
        layers3, tags = source_directions(stim, st0, ex3m, ex1, inj_layer, lm.n_layers, bases, lm.device)
        matched = matched_injection_M({a: per_alpha[a] for a in per_alpha}, men)
        ex3t = cached(out / "exp3_transplant.pt", dict(base, betas=args.betas, alpha_ref=args.alpha_ref),
                      lambda: run_exp3_transplant(lm, stim, items, ex1, tags, st0, args, inj_vec, inj_layer))
        trans, pvals = [], []
        for name, P in ex3t["P"].items():
            pc = estimates(P, items, stim)
            record_estimates(name, pc)
            d = compare(pc, men)
            trans.append([name, summary_row(pc), d])
            pvals.append(d["M"]["p"])
        info["exp3"] = dict(
            mention=summary_row(men),
            matched=describe([v for v, _ in matched.values()]),
            diff=describe([men[k]["M"] - matched[k][0] for k in men]),
            in_range=sum(ok for _, ok in matched.values()), n=len(matched),
            transplant=[(n, r, d, p) for (n, r, d), p in zip(trans, holm(pvals))], layers=layers3)
        cond_rows += [("mention only", summary_row(men))] + [(n, r) for n, r, _ in trans]
        results["exp3"] = {k: v for k, v in info["exp3"].items() if k != "transplant"}
        results["exp3"]["transplant"] = {n: dict(summary=r, vs_mention=d) for n, r, d in trans}

    (out / "results.json").write_text(json.dumps(results, indent=1, default=str))
    with (out / "estimates.csv").open("w", newline="") as f:
        if csv_rows:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
    write_report(out, info)
    plots(out, info.get("grid"), ex1, cond_rows, inj_layer)
    log(f"done in {(time.time() - t_start) / 60:.1f} min -> {out / 'summary.md'}")


if __name__ == "__main__":
    main()
