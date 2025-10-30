import re


def clear_text(text):
    return re.sub(r" +", " ", re.sub(r"[^а-я,.?! ]+", " ", text.lower()))
