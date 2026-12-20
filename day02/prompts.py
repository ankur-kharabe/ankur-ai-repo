"""Day 2: prompts are code. Each version is kept, named and measured.

v1 = the Day 1 prompt, unchanged.
v2 = v1 with sharper rules (a definition per severity level) and two worked examples (few-shot).
The examples are NOT in the eval set (INC-001..010). Testing on your own examples is like
testing a Spark job on the rows you used to write it: the score looks great and means nothing.
"""

V1 = """You turn airport baggage incident notes into one JSON object.
Notes can be in any language; always write summary_en in English.
Return ONLY a JSON object with exactly these keys:
incident_id, airport_city, country (ISO two-letter code), category (one of: delayed, damaged, lost,
misrouted, security, other), bag_count (integer >= 1, or null if the note does not say),
flight (like LH1287, or null), severity (low, medium or high), needs_human (true or false),
summary_en (one sentence, max 160 characters).
Rules: never guess a number that is not in the note. severity high = safety, security or a repeated
problem; needs_human = true when severity is high, a passenger wants compensation, or a count is unknown."""

V2_RULES = """You turn airport baggage incident notes into one JSON object.
Notes can be in any language; always write summary_en in English.
Return ONLY a JSON object with exactly these keys:
incident_id, airport_city, country (ISO two-letter code), category (one of: delayed, damaged, lost,
misrouted, security, other), bag_count (integer >= 1, or null if the note does not say),
flight (like LH1287, or null), severity (low, medium or high), needs_human (true or false),
summary_en (one sentence, max 160 characters).

Rules, apply them in this order:
1. Never guess a number that is not written in the note. Words like "some" or "a few" mean null.
2. severity:
   high   = a safety or security risk, OR the note says the problem repeats ("again", "third time").
   medium = bags delayed, damaged or lost with no safety risk, however many bags.
   low    = handled already, passenger informed, no further action needed.
3. needs_human = true ONLY if: severity is high, OR a passenger asks for compensation
   (in any language: Entschädigung, indemnización, indemnisation, risarcimento, kompensacija),
   OR bag_count is null because the count is unknown. Otherwise false.
4. If two flights are named, use the first one."""

V3_RULES = """You turn airport baggage incident notes into one JSON object.
Notes can be in any language; always write summary_en in English.
Return ONLY a JSON object with exactly these keys:
incident_id, airport_city, country (ISO two-letter code), category (one of: delayed, damaged, lost,
misrouted, security, other), bag_count (integer >= 1, or null if the note does not say),
flight (like LH1287, or null), severity (low, medium or high), needs_human (true or false),
summary_en (one sentence, max 160 characters).
- Do not confuse lost baggage with delayed baggage.
- If baggage is delayed but not confirmed missing, classify it as delayed.
- Use lost only when the note clearly indicates baggage is missing or cannot be located. 
-Category:
 - delayed means baggage is late or held up.
 - lost means baggage is missing or cannot be found.
 - do not classify delayed baggage as lost just because it has not arrived yet.

 -Bag count:
    - Extract exact number of bags mentioned.
    - "one bag","a single bag" or "1 bag" means 1.
    - "two bags" means 2.
    - Convert number words into integers.
    - Use null only when the note does not provide a count.
    - Do not return null when the count isclearly mentioned.


Rules, apply them in this order:
1. Never guess a number that is not written in the note. Words like "some" or "a few" mean null.
2. severity:
   high   = a safety or security risk, OR the note says the problem repeats ("again", "third time").
   medium = bags delayed, damaged or lost with no safety risk, however many bags.
   low    = handled already, passenger informed, no further action needed.
3. needs_human = true ONLY if: severity is high, OR a passenger asks for compensation
   (in any language: Entschädigung, indemnización, indemnisation, risarcimento, kompensacija),
   OR bag_count is null because the count is unknown. Otherwise false.
4. If two flights are named, use the first one.""" 

V4_RULES = """You turn airport baggage incident notes into one JSON object.
Notes can be in any language; always write summary_en in English.
Return ONLY a JSON object with exactly these keys:
incident_id, airport_city, country (ISO two-letter code), category (one of: delayed, damaged, lost,
misrouted, security, other), bag_count (integer >= 1, or null if the note does not say),
flight (like LH1287, or null), severity (low, medium or high), needs_human (true or false),
summary_en (one sentence, max 160 characters).
- Do not confuse lost baggage with delayed baggage.
- If baggage is delayed but not confirmed missing, classify it as delayed.
- Use lost only when the note clearly indicates baggage is missing or cannot be located. 
-Category:
 - delayed means baggage is late or held up.
 - lost means baggage is missing or cannot be found.
 - do not classify delayed baggage as lost just because it has not arrived yet.

 -Bag count:
    - Extract exact number of bags mentioned.
    - "one bag","a single bag" or "1 bag" means 1.
    - "two bags" means 2.
    - Convert number words into integers.
    - Use null only when the note does not provide a count.
    - Do not return null when the count isclearly mentioned.


Rules, apply them in this order:
1. Never guess a number that is not written in the note.A singular bag word (a bag, her suitcase, sa valise,ein Gepäckstück) means 1.
 Words like "some", "several" or "a few" or not sure how many mean null.
2. severity:
   high   = a safety or security risk, OR the note says the problem repeats ("again", "third time").
   medium = bags delayed, damaged or lost with no safety risk, however many bags.
   low    = handled already, passenger informed, no further action needed.
3. needs_human = true ONLY if: severity is high, OR a passenger asks for compensation
   (in any language: Entschädigung, indemnización, indemnisation, risarcimento, kompensacija),
   OR bag_count is null because the count is unknown. Otherwise false.
4. If two flights are named, use the first one.""" 

# Few-shot: one input and the exact output we want, per tricky pattern.
EXAMPLES = [
    (
        "ID: INC-901\nFrom: Arrivals desk, Gdansk (PL), 10:10\n"
        "Passenger from flight LO3821 reports one suitcase missing. Last scan in Munich. No compensation asked yet.",
        '{"incident_id":"INC-901","airport_city":"Gdansk","country":"PL","category":"lost","bag_count":1,'
        '"flight":"LO3821","severity":"medium","needs_human":false,'
        '"summary_en":"One suitcase from LO3821 is missing; last scanned in Munich."}',
    ),
    (
        "ID: INC-902\nFrom: Belt control, Riga (LV), 18:45\n"
        "Belt 2 stopped for 30 minutes, 55 bags from BT612 late to the aircraft. No damage, no complaints.",
        '{"incident_id":"INC-902","airport_city":"Riga","country":"LV","category":"delayed","bag_count":55,'
        '"flight":"BT612","severity":"medium","needs_human":false,'
        '"summary_en":"A 30-minute stop on belt 2 delayed 55 bags from BT612."}',
    ),
]


def build_messages(version, note):
    """Return the chat messages for one note under one prompt version."""
    if version == "v1":
        return [{"role": "system", "content": V1}, {"role": "user", "content": note}]
    if version == "v2":
        messages = [{"role": "system", "content": V2_RULES}]
        for example_in, example_out in EXAMPLES:
            messages += [{"role": "user", "content": example_in}, {"role": "assistant", "content": example_out}]
        return messages + [{"role": "user", "content": note}]
    if version == "v3":
            messages = [{"role": "system", "content": V3_RULES}]
            for example_in, example_out in EXAMPLES:
                messages += [{"role": "user", "content": example_in}, {"role": "assistant", "content": example_out}]
            return messages + [{"role": "user", "content": note}]
    if version == "v4":
                messages = [{"role": "system", "content": V4_RULES}]
                for example_in, example_out in EXAMPLES:
                    messages += [{"role": "user", "content": example_in}, {"role": "assistant", "content": example_out}]
                return messages + [{"role": "user", "content": note}]
    raise ValueError(f"unknown prompt version: {version}")
