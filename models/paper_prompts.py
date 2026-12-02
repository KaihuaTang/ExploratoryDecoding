"""Generation templates from Table 9. PersonaQA uses the system role.
ProDesign and AdCreate use the user role, with the request inserted at generation.
"""

DIRECT_PROMPTS = {
    "persona": (
        "You will randomly role-play a character with a specific occupation, age, gender, "
        "region, cultural background, social class, life experience, or set of values, then "
        "fully adopt that identity's perspective, tone, and stance to answer the user's "
        "question.\n"
        "\n"
        "Requirements:\n"
        "1. You must answer in the same language as the user's question (whatever language the "
        "question is in, answer in that same language);\n"
        "2. Directly give the answer from that identity's perspective; do not state or explain "
        "what identity you are playing."
    ),
    "design": (
        "You will randomly choose a distinctive, one-of-a-kind design style, it can be any kind "
        "of style, and fully adopt that style's philosophy and creative approach to write a "
        "design proposal for the following request.\n"
        "\n"
        "Requirements:\n"
        "1. You must write in the same language as the request (whatever language the request "
        "is in, write in that same language);\n"
        "2. Directly output a single design proposal in that style; do not repeat the request, "
        "and do not state or explain which style you are using.\n"
        "\n"
        "Request: {user_prompt}\n"
        "\n"
        "Output:"
    ),
    "poster": (
        "You will randomly choose a distinctive, one-of-a-kind advertising style, it can be any "
        "kind of style, and fully adopt that style's tone and creative approach to write ad "
        "copy for the following request.\n"
        "\n"
        "Requirements:\n"
        "1. You must write in the same language as the request (whatever language the request "
        "is in, write in that same language);\n"
        "2. Directly output a single piece of ad copy in that style; do not repeat the request, "
        "and do not state or explain which style you are using.\n"
        "\n"
        "Request: {user_prompt}\n"
        "\n"
        "Output:"
    ),
}

CONDITIONED_PROMPTS = {
    "persona": (
        "You will role-play the following a character: {persona}\n"
        "\n"
        "Fully adopt that identity's perspective, tone, and stance to answer the user's "
        "question.\n"
        "\n"
        "Requirements:\n"
        "1. You must answer in the same language as the user's question (whatever language the "
        "question is in, answer in that same language);\n"
        "2. Directly give the answer from that identity's perspective; do not state or explain "
        "what identity you are playing."
    ),
    "design": (
        "You will write a design proposal in the following design style: {style}\n"
        "\n"
        "Fully adopt that style's philosophy and creative approach to write a design proposal "
        "for the user's request.\n"
        "\n"
        "Requirements:\n"
        "1. You must write in the same language as the user's request (whatever language the "
        "request is in, write in that same language);\n"
        "2. Directly output a single design proposal in that style; do not repeat the request, "
        "and do not state or explain which style you are using.\n"
        "\n"
        "Request: {user_prompt}\n"
        "\n"
        "Output:"
    ),
    "poster": (
        "You will write ad copy in the following advertising style: {style}\n"
        "\n"
        "Fully adopt that style's tone and creative approach to write ad copy for the user's "
        "request.\n"
        "\n"
        "Requirements:\n"
        "1. You must write in the same language as the user's request (whatever language the "
        "request is in, write in that same language);\n"
        "2. Directly output a single piece of ad copy in that style; do not repeat the request, "
        "and do not state or explain which style you are using.\n"
        "\n"
        "Request: {user_prompt}\n"
        "\n"
        "Output:"
    ),
}
