"""A seeded synthetic function-calling dataset.

Twelve tools, a few phrasings per tool, and argument values drawn from small
closed pools. The point is a controlled task that a model of a few million
parameters can learn in minutes, with gold calls that are exact by
construction. It measures format learning and argument copying on a closed
tool universe; it says nothing about generalisation to unseen tools.
"""

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from scratchgpt.toolcall.format import Example, ToolCall, ToolSpec

Slot = Callable[[random.Random], tuple[str, Any]]


def _choice(*values: str) -> Slot:
    """A slot whose surface text is the argument value itself."""

    def sample(rng: random.Random) -> tuple[str, Any]:
        value = rng.choice(values)
        return value, value

    return sample


def _mapped(*pairs: tuple[str, Any]) -> Slot:
    """A slot whose wording differs from its value, such as "plus" for `add`."""

    def sample(rng: random.Random) -> tuple[str, Any]:
        return rng.choice(pairs)

    return sample


def _integer(low: int, high: int) -> Slot:
    def sample(rng: random.Random) -> tuple[str, Any]:
        value = rng.randint(low, high)
        return str(value), value

    return sample


def _path() -> Slot:
    folders = ("src", "docs", "tests", "data", "notes", "scripts")
    stems = ("main", "utils", "report", "config", "readme", "index", "notes", "plan")
    suffixes = (".py", ".md", ".txt", ".json")

    def sample(rng: random.Random) -> tuple[str, Any]:
        path = f"{rng.choice(folders)}/{rng.choice(stems)}{rng.choice(suffixes)}"
        return path, path

    return sample


CITIES = (
    "Paris", "London", "Tokyo", "Cairo", "Lima", "Oslo", "Rome", "Delhi", "Berlin", "Madrid",
    "Vienna", "Dublin", "Lisbon", "Prague", "Athens", "Seoul", "Bangkok", "Nairobi", "Toronto",
    "Sydney", "Mumbai", "Chicago", "Boston", "Denver", "Zurich", "Geneva", "Hanoi", "Manila",
    "Jakarta", "Santiago",
)  # fmt: skip
ROOMS = ("kitchen", "bedroom", "office", "garage", "hallway", "bathroom")
CURRENCIES = ("usd", "eur", "gbp", "jpy", "inr", "cad", "aud", "chf")
LANGUAGES = ("french", "spanish", "german", "italian", "hindi", "japanese", "dutch", "swedish")
GENRES = ("jazz", "rock", "pop", "classical", "blues", "folk", "techno", "reggae")
LABELS = ("pasta", "laundry", "tea", "meeting", "workout", "bread", "nap", "call", "eggs", "bus")
TODOS = (
    "buy milk", "call the plumber", "water the plants", "book a dentist visit", "renew the pass",
    "clean the desk", "pay the rent", "fix the bike", "write the report", "send the parcel",
)  # fmt: skip
PHRASES = (
    "good morning", "thank you", "see you soon", "where is the station", "how are you",
    "happy birthday", "the bill please", "good night", "I am lost", "nice to meet you",
)  # fmt: skip
FAILURE_REASONS = (
    "not found", "timeout", "permission denied", "invalid input", "rate limited",
    "service unavailable",
)  # fmt: skip


def _string(max_length: int = 40) -> dict[str, Any]:
    return {"type": "string", "maxLength": max_length}


def _enum(values: tuple[str, ...]) -> dict[str, Any]:
    return {"type": "string", "enum": list(values)}


def _int(low: int, high: int) -> dict[str, Any]:
    return {"type": "integer", "minimum": low, "maximum": high}


def _spec(name: str, description: str, required: list[str], **props: dict[str, Any]) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=description,
        parameters={"type": "object", "properties": props, "required": required},
    )


@dataclass(frozen=True)
class _Family:
    """One tool with its phrasings; each phrasing fills slots and may fix arguments."""

    spec: ToolSpec
    slots: dict[str, Slot]
    templates: tuple[str, ...]


_FAMILIES: tuple[_Family, ...] = (
    _Family(
        _spec("get_weather", "Current weather for a city.", ["city", "unit"],
              city=_string(), unit=_enum(("celsius", "fahrenheit"))),
        {"city": _choice(*CITIES), "unit": _choice("celsius", "fahrenheit")},
        ("What is the weather in {city} in {unit}?", "Tell me the {unit} forecast for {city}.",
         "How warm is it in {city}? Use {unit}.", "I need the weather for {city} in {unit}."),
    ),
    _Family(
        _spec("set_timer", "Start a countdown timer.", ["minutes"],
              minutes=_int(1, 180), label=_string()),
        {"minutes": _integer(1, 180), "label": _choice(*LABELS)},
        ("Set a timer for {minutes} minutes.", "Start a {minutes} minute timer called {label}.",
         "Remind me in {minutes} minutes about the {label}.",
         "Timer for {minutes} minutes please."),
    ),
    _Family(
        _spec("convert_currency", "Convert an amount between currencies.",
              ["amount", "source", "target"],
              amount=_int(1, 9999), source=_enum(CURRENCIES), target=_enum(CURRENCIES)),
        {"amount": _integer(1, 9999), "source": _choice(*CURRENCIES),
         "target": _choice(*CURRENCIES)},
        ("Convert {amount} {source} to {target}.", "How much is {amount} {source} in {target}?",
         "Change {amount} {source} into {target}."),
    ),
    _Family(
        _spec("search_flights", "Search for flights between two cities.",
              ["origin", "destination", "passengers"],
              origin=_string(), destination=_string(), passengers=_int(1, 9)),
        {"origin": _choice(*CITIES), "destination": _choice(*CITIES),
         "passengers": _integer(1, 9)},
        ("Find flights from {origin} to {destination} for {passengers} people.",
         "I want to fly from {origin} to {destination} with {passengers} passengers.",
         "Search flights {origin} to {destination}, {passengers} travellers."),
    ),
    _Family(
        _spec("add_todo", "Add an item to the to-do list.", ["title", "priority"],
              title=_string(), priority=_enum(("low", "medium", "high"))),
        {"title": _choice(*TODOS), "priority": _choice("low", "medium", "high")},
        ("Add {title} to my list with {priority} priority.",
         "Put {title} on my to-do list, priority {priority}.",
         "New {priority} priority task: {title}."),
    ),
    _Family(
        _spec("play_music", "Play music of a genre at a volume.", ["genre", "volume"],
              genre=_enum(GENRES), volume=_int(0, 100)),
        {"genre": _choice(*GENRES), "volume": _integer(0, 100)},
        ("Play some {genre} at volume {volume}.", "Put on {genre} music, volume {volume}.",
         "I want to hear {genre} at {volume} percent volume."),
    ),
    _Family(
        _spec("read_file", "Read a text file.", ["path"], path=_string(60)),
        {"path": _path()},
        ("Open the file {path}.", "Show me what is in {path}.", "Read {path} for me.",
         "Print the contents of {path}."),
    ),
    _Family(
        _spec("calculate", "Apply an arithmetic operation to two integers.",
              ["left", "right", "operation"],
              left=_int(0, 999), right=_int(0, 999),
              operation=_enum(("add", "subtract", "multiply", "divide"))),
        {"left": _integer(0, 999), "right": _integer(0, 999),
         "operation": _mapped(("plus", "add"), ("minus", "subtract"), ("times", "multiply"),
                              ("divided by", "divide"))},
        ("What is {left} {operation} {right}?", "Compute {left} {operation} {right}.",
         "Work out {left} {operation} {right} for me."),
    ),
    _Family(
        _spec("set_thermostat", "Set the target temperature of a room.", ["room", "temperature"],
              room=_enum(ROOMS), temperature=_int(10, 30)),
        {"room": _choice(*ROOMS), "temperature": _integer(10, 30)},
        ("Set the {room} to {temperature} degrees.", "Make the {room} {temperature} degrees.",
         "Heat the {room} to {temperature}."),
    ),
    _Family(
        _spec("translate", "Translate a phrase into a language.", ["text", "language"],
              text=_string(), language=_enum(LANGUAGES)),
        {"text": _choice(*PHRASES), "language": _choice(*LANGUAGES)},
        ("Translate {text} into {language}.", "How do you say {text} in {language}?",
         "Say {text} in {language}."),
    ),
    _Family(
        _spec("toggle_light", "Switch a room light on or off.", ["room", "on"],
              room=_enum(ROOMS), on={"type": "boolean"}),
        {"room": _choice(*ROOMS), "on": _mapped(("on", True), ("off", False))},
        ("Turn {on} the light in the {room}.", "Switch the {room} light {on}.",
         "Please turn the {room} light {on}."),
    ),
    _Family(
        _spec("list_files", "List the files in a directory.", ["directory"],
              directory=_string(), recursive={"type": "boolean"}),
        {"directory": _choice("src", "docs", "tests", "data", "notes", "scripts"),
         "recursive": _mapped(("including subfolders", True))},
        ("List the files in {directory}.", "What files are in {directory}?",
         "List everything under {directory} {recursive}."),
    ),
)  # fmt: skip

TOOL_UNIVERSE: tuple[ToolSpec, ...] = tuple(family.spec for family in _FAMILIES)


def tool_by_name(name: str) -> ToolSpec:
    for spec in TOOL_UNIVERSE:
        if spec.name == name:
            return spec
    raise KeyError(name)


def _one_example(rng: random.Random, answer_rate: float) -> Example:
    family = rng.choice(_FAMILIES)
    template = rng.choice(family.templates)
    surfaces: dict[str, str] = {}
    arguments: dict[str, Any] = {}
    for name in family.spec.parameters["properties"]:
        if "{" + name + "}" in template:
            surfaces[name], arguments[name] = family.slots[name](rng)
    request = template.format(**surfaces)
    others = [spec for spec in TOOL_UNIVERSE if spec.name != family.spec.name]
    offered = [family.spec, *rng.sample(others, rng.randint(2, 4))]
    rng.shuffle(offered)
    call = ToolCall(name=family.spec.name, arguments=arguments)
    result = answer = None
    if rng.random() < answer_rate:
        if rng.random() < 0.5:
            result = '{"status":"ok"}'
            answer = f"The {call.name} call succeeded."
        else:
            reason = rng.choice(FAILURE_REASONS)
            result = f'{{"status":"error","reason":"{reason}"}}'
            answer = f"The {call.name} call failed: {reason}."
    return Example(tools=offered, request=request, call=call, result=result, answer=answer)


def generate_examples(
    count: int, seed: int, exclude_requests: frozenset[str] = frozenset(), answer_rate: float = 0.3
) -> list[Example]:
    """Generate `count` examples; none repeats a request in `exclude_requests`."""
    rng = random.Random(seed)
    examples: list[Example] = []
    attempts = 0
    while len(examples) < count:
        attempts += 1
        if attempts > 50 * count + 1000:
            raise RuntimeError("could not generate enough examples outside the excluded set")
        example = _one_example(rng, answer_rate)
        if example.request not in exclude_requests:
            examples.append(example)
    return examples


def generate_split(
    train_count: int, test_count: int, seed: int
) -> tuple[list[Example], list[Example]]:
    """A train and a test set with no request string in common.

    Test requests are unique among themselves and are generated first; the
    training generator then rejects any request that the test set contains.
    """
    rng_seed = seed * 2 + 1
    test: list[Example] = []
    seen: set[str] = set()
    for example in generate_examples(test_count * 3, rng_seed, answer_rate=0.0):
        if example.request not in seen:
            seen.add(example.request)
            test.append(example)
        if len(test) == test_count:
            break
    if len(test) < test_count:
        raise RuntimeError("could not generate enough unique test requests")
    train = generate_examples(train_count, seed * 2, exclude_requests=frozenset(seen))
    return train, test
