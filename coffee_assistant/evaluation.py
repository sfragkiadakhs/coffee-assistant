def classify(answer):
    """Say what kind of answer the bot gave: "db", "web" or "refuse"."""
    if "source: coffee database" in answer.lower():
        return "db"
    if "source:" in answer.lower():
        return "web"
    return "refuse"


def score_case(question, expected, ask, runs=3):
    """Ask the same question `runs` times and count how often the answer type is `expected`."""
    counter = 0
    for i in range(0,runs):
        answer = ask(question)
        if classify(answer) == expected:
            counter += 1
    return counter
