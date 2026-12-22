"""
brain_dataset.py
================
Unified dataset connecting all brain components:
  - bio_brain.py / auto_train.py / interact.py  → association pairs
  - cortex.py (Broca's area)                    → emotion + concept → sentence
  - auto_associate.py                           → dreaming vocabulary
  - DriveSystem (limbic)                        → emotion → tone mapping
"""


# ============================================================
# SECTION 1: CORE ASSOCIATIONS (Hippocampus / SNN training)
# ============================================================
# Format: (input, target) pairs for Hebbian learning

def get_social_dataset():
    """Greetings, politeness, and social interactions."""
    return [
        ("hello", "hi"), ("hi", "hello"), ("good morning", "hello"),
        ("good night", "bye"), ("thank you", "welcome"), ("sorry", "ok"),
        ("please", "yes"), ("how are you", "good"), ("who are you", "bio brain"),
        ("goodbye", "bye"), ("welcome", "hello"), ("excuse me", "sorry"),
        ("what is this", "book"),
    ]


def get_animals_dataset():
    """Animals and their sounds/actions."""
    return [
        ("cat", "meow"), ("dog", "woof"), ("bird", "tweet"),
        ("lion", "roar"), ("snake", "slither"), ("fish", "swim"),
        ("bee", "honey"), ("spider", "web"), ("butterfly", "fly"),
        ("elephant", "big"), ("mouse", "small"), ("frog", "jump"),
    ]


def get_food_dataset():
    """Food, drink, and consumption."""
    return [
        ("apple", "eat"), ("water", "drink"), ("bread", "eat"),
        ("milk", "drink"), ("rice", "eat"), ("tea", "drink"),
        ("hungry", "eat"), ("thirsty", "drink"), ("banana", "eat"),
        ("juice", "drink"), ("cake", "eat"), ("coffee", "drink"),
    ]


def get_actions_dataset():
    """Verbs, commands, and physical actions."""
    return [
        ("go", "stop"), ("run", "fast"), ("walk", "slow"),
        ("read", "book"), ("write", "pen"), ("sleep", "bed"),
        ("sit", "chair"), ("stand", "up"), ("open", "door"),
        ("close", "window"), ("jump", "high"), ("swim", "water"),
        ("bed", "sleep"),
    ]


def get_emotions_dataset():
    """Emotional states and expressions."""
    return [
        ("happy", "smile"), ("sad", "cry"), ("angry", "mad"),
        ("scared", "run"), ("excited", "jump"), ("tired", "sleep"),
        ("bored", "stop"), ("curious", "ask"), ("calm", "breathe"),
        ("nervous", "shake"), ("proud", "smile"), ("lonely", "friend"),
    ]


def get_nature_dataset():
    """Natural world and weather."""
    return [
        ("rain", "wet"), ("sun", "warm"), ("snow", "cold"),
        ("wind", "blow"), ("fire", "hot"), ("ice", "cold"),
        ("storm", "loud"), ("cloud", "sky"), ("ocean", "deep"),
        ("mountain", "high"), ("forest", "trees"), ("river", "flow"),
    ]


def get_objects_dataset():
    """Physical objects and their properties."""
    return [
        ("book", "read"), ("car", "wheel"), ("house", "door"),
        ("tree", "leaf"), ("flower", "petal"), ("clock", "time"),
        ("phone", "call"), ("key", "lock"), ("light", "see"),
        ("music", "hear"), ("picture", "see"), ("mirror", "look"),
    ]


def get_abstract_dataset():
    """Abstract concepts and relationships."""
    return [
        ("love", "heart"), ("hate", "anger"), ("peace", "calm"),
        ("truth", "real"), ("lie", "false"), ("dream", "sleep"),
        ("thought", "mind"), ("idea", "think"), ("time", "clock"),
        ("life", "live"), ("death", "end"), ("hope", "future"),
    ]


def get_relationships_dataset():
    """People and social connections."""
    return [
        ("mother", "family"), ("father", "family"), ("friend", "together"),
        ("teacher", "learn"), ("student", "study"), ("doctor", "help"),
        ("baby", "small"), ("child", "play"), ("stranger", "unknown"),
        ("neighbor", "near"), ("enemy", "fight"), ("partner", "love"),
    ]


# ============================================================
# SECTION 2: SPEECH TRAINING (Broca's Area / cortex.py)
# ============================================================
# Format: (emotion, concept, sentence) triples
# Emotions: social, curious, bored, calm

def get_speech_dataset():
    """Training data for the speech generation module."""
    return [
        # --- Social + concepts ---
        ("social", "hello", "hey there how are you doing today"),
        ("social", "eat", "hey you should grab something to eat"),
        ("social", "drink", "come on let's have a drink together"),
        ("social", "meow", "aww a cat they are so cute right"),
        ("social", "stop", "let's take a break and talk about something else"),
        ("social", "read", "what are you reading i'd love to hear about it"),
        ("social", "sleep", "you look tired maybe get some rest soon"),
        ("social", "friend", "i really enjoy spending time with you"),
        ("social", "happy", "you seem really happy today what happened"),
        ("social", "play", "want to do something fun together"),

        # --- Curious + concepts ---
        ("curious", "hello", "hello tell me more about yourself"),
        ("curious", "book", "what is that book about i want to know"),
        ("curious", "read", "tell me more about what you are reading"),
        ("curious", "meow", "a cat i wonder what it is doing right now"),
        ("curious", "stop", "wait why did we stop i want to know more"),
        ("curious", "dream", "what did you dream about last night"),
        ("curious", "think", "what are you thinking about right now"),
        ("curious", "nature", "how does that work i find it fascinating"),
        ("curious", "time", "how long has it been since that happened"),
        ("curious", "stranger", "who is that i have not seen them before"),

        # --- Bored + concepts ---
        ("bored", "stop", "can we please stop this is getting dull"),
        ("bored", "sleep", "ugh maybe i should just go to sleep"),
        ("bored", "hello", "hi yeah whatever"),
        ("bored", "read", "reading again"),
        ("bored", "eat", "food again"),
        ("bored", "drink", "another drink"),
        ("bored", "walk", "walking again this is so repetitive"),
        ("bored", "wait", "how much longer do we have to wait"),
        ("bored", "sit", "i have been sitting here forever"),
        ("bored", "listen", "i have heard this story before"),

        # --- Calm + concepts ---
        ("calm", "sleep", "take a deep breath and get some rest"),
        ("calm", "drink", "slowly have a drink of water and relax"),
        ("calm", "read", "find a quiet spot and read for a while"),
        ("calm", "hello", "hello i hope you are having a peaceful day"),
        ("calm", "nature", "the world is quiet and beautiful right now"),
        ("calm", "breathe", "just breathe in and let go of tension"),
        ("calm", "peace", "everything is okay in this moment"),
        ("calm", "night", "the night is calm and still"),
        ("calm", "water", "the water is gentle and soothing"),
        ("calm", "alone", "it is nice to have some quiet time"),
    ]


# ============================================================
# SECTION 3: EMOTION/DRIVE MAPPINGS (Limbic System)
# ============================================================

def get_emotion_tokens():
    """Maps drive states to emotion tokens for Broca's area."""
    return ["social", "curious", "bored", "calm"]


def get_drive_to_emotion():
    """Maps DriveSystem dominant drives to emotion tokens."""
    return {
        "curiosity": "curious",
        "social": "social",
        "boredom": "bored",
        "knowledge": "curious",
        "balanced": "calm",
    }


def get_emotion_modifiers():
    """How each emotion affects speech generation parameters."""
    return {
        "social": {"temperature": 0.9, "max_len": 14, "energy": "high"},
        "curious": {"temperature": 0.8, "max_len": 14, "energy": "medium"},
        "bored": {"temperature": 0.5, "max_len": 8, "energy": "low"},
        "calm": {"temperature": 0.7, "max_len": 12, "energy": "low"},
    }


# ============================================================
# SECTION 4: DREAMING VOCABULARY (auto_associate.py)
# ============================================================

def get_dream_vocabulary():
    """Full vocabulary for autonomous association/dreaming."""
    all_pairs = get_all_association_pairs()
    words = set()
    for input_word, target_word in all_pairs:
        words.add(input_word)
        words.add(target_word)
    return sorted(words)


def get_dream_categories():
    """Categorized vocabulary for structured dreaming."""
    return {
        "social": [w for pair in get_social_dataset() for w in pair],
        "animals": [w for pair in get_animals_dataset() for w in pair],
        "food": [w for pair in get_food_dataset() for w in pair],
        "actions": [w for pair in get_actions_dataset() for w in pair],
        "emotions": [w for pair in get_emotions_dataset() for w in pair],
        "nature": [w for pair in get_nature_dataset() for w in pair],
        "objects": [w for pair in get_objects_dataset() for w in pair],
        "abstract": [w for pair in get_abstract_dataset() for w in pair],
        "relationships": [w for pair in get_relationships_dataset() for w in pair],
    }


# ============================================================
# SECTION 5: CURRICULUM & AGGREGATION
# ============================================================

def get_all_association_pairs():
    """All word-to-word associations combined."""
    pairs = []
    pairs.extend(get_social_dataset())
    pairs.extend(get_animals_dataset())
    pairs.extend(get_food_dataset())
    pairs.extend(get_actions_dataset())
    pairs.extend(get_emotions_dataset())
    pairs.extend(get_nature_dataset())
    pairs.extend(get_objects_dataset())
    pairs.extend(get_abstract_dataset())
    pairs.extend(get_relationships_dataset())
    return pairs


def get_curriculum_order():
    """Recommended training order: simple → complex."""
    return [
        ("Social (Greetings)", get_social_dataset()),
        ("Animals (Sounds)", get_animals_dataset()),
        ("Food & Drink", get_food_dataset()),
        ("Actions (Verbs)", get_actions_dataset()),
        ("Emotions (States)", get_emotions_dataset()),
        ("Nature (Physical)", get_nature_dataset()),
        ("Objects (Things)", get_objects_dataset()),
        ("Relationships (People)", get_relationships_dataset()),
        ("Abstract (Ideas)", get_abstract_dataset()),
    ]


def get_dataset_stats():
    """Summary statistics for the full dataset."""
    pairs = get_all_association_pairs()
    speech = get_speech_dataset()
    vocab = get_dream_vocabulary()
    return {
        "total_association_pairs": len(pairs),
        "total_speech_examples": len(speech),
        "unique_vocabulary_size": len(vocab),
        "emotion_categories": len(get_emotion_tokens()),
        "curriculum_stages": len(get_curriculum_order()),
    }


# ============================================================
# SECTION 6: INTEGRATION HELPERS
# ============================================================

def get_training_pairs_for_snn(stage: str = "all"):
    """Get association pairs for bio_brain.py / auto_train.py.
    stage: 'all' or a specific curriculum stage name."""
    if stage == "all":
        return get_all_association_pairs()
    for name, pairs in get_curriculum_order():
        if stage.lower() in name.lower():
            return pairs
    return get_all_association_pairs()


def get_speech_training_for_cortex(emotion: str = None):
    """Get speech triples for cortex.py / Broca's area.
    emotion: None for all, or filter by specific emotion."""
    data = get_speech_dataset()
    if emotion is None:
        return data
    return [(e, c, s) for e, c, s in data if e == emotion]


def get_concept_to_sentences():
    """Maps each concept to all available sentences (across emotions)."""
    mapping = {}
    for emotion, concept, sentence in get_speech_dataset():
        if concept not in mapping:
            mapping[concept] = []
        mapping[concept].append({"emotion": emotion, "sentence": sentence})
    return mapping


def get_associations_for_concept(concept: str):
    """Find all associations where this concept appears."""
    results = {"as_input": [], "as_target": []}
    for input_word, target_word in get_all_association_pairs():
        if input_word == concept:
            results["as_input"].append(target_word)
        if target_word == concept:
            results["as_target"].append(input_word)
    return results


def get_emotional_response(concept: str, emotion: str):
    """Find the best speech response for a concept + emotion combo."""
    for e, c, sentence in get_speech_dataset():
        if e == emotion and c == concept:
            return sentence
    # Fallback: find any sentence for this concept
    for e, c, sentence in get_speech_dataset():
        if c == concept:
            return sentence
    # Final fallback: generic response
    return f"i notice {concept} and i feel {emotion} about it"


# ============================================================
# MAIN: Print stats when run directly
# ============================================================

if __name__ == "__main__":
    stats = get_dataset_stats()
    print("=== Brain Dataset Statistics ===")
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print("\n=== Curriculum Order ===")
    for name, pairs in get_curriculum_order():
        print(f"  {name}: {len(pairs)} pairs")

    print("\n=== Sample Speech Data ===")
    for emotion, concept, sentence in get_speech_dataset()[:5]:
        print(f"  [{emotion}] {concept} -> '{sentence}'")

    print("\n=== Dream Vocabulary (first 20) ===")
    vocab = get_dream_vocabulary()
    print(f"  {vocab[:20]}")
    print(f"  ... total: {len(vocab)} words")