"""Validators for extracted identifier values. Standard library only.

Each function takes the value as it appears in the text (separators allowed)
and answers one question: does this value pass the documented check.
"""
import ipaddress
import re

_NON_DIGIT = re.compile(r"\D+")


def digits(value):
    return _NON_DIGIT.sub("", value)


def _inn_digit(number, weights):
    return sum(int(a) * b for a, b in zip(number, weights)) % 11 % 10


def inn_valid(value):
    number = digits(value)
    if len(number) == 10:
        return _inn_digit(number, (2, 4, 10, 3, 5, 9, 4, 6, 8)) == int(number[9])
    if len(number) == 12:
        return (_inn_digit(number, (7, 2, 4, 10, 3, 5, 9, 4, 6, 8)) == int(number[10])
                and _inn_digit(number, (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)) == int(number[11]))
    return False


def ogrn_valid(value):
    number = digits(value)
    if len(number) == 13 and number[0] != "0":
        return int(number[:12]) % 11 % 10 == int(number[12])
    if len(number) == 15 and number[0] in "34":
        return int(number[:14]) % 13 % 10 == int(number[14])
    return False


def snils_valid(value):
    number = digits(value)
    if len(number) != 11:
        return False
    total = sum(int(number[i]) * (9 - i) for i in range(9))
    if total > 101:
        total %= 101
    control = total % 101
    if control in (100, 101):
        control = 0
    return control == int(number[9:])


def luhn_valid(value):
    number = digits(value)
    if not number:
        return False
    total = 0
    for index, char in enumerate(reversed(number)):
        digit = int(char)
        if index % 2:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


# ISO 13616 lengths per country, from the SWIFT IBAN registry.
IBAN_LENGTHS = {
    "AD": 24, "AE": 23, "AL": 28, "AT": 20, "AZ": 28, "BA": 20, "BE": 16, "BG": 22,
    "BH": 22, "BR": 29, "BY": 28, "CH": 21, "CR": 22, "CY": 28, "CZ": 24, "DE": 22,
    "DK": 18, "DO": 28, "EE": 20, "EG": 29, "ES": 24, "FI": 18, "FO": 18, "FR": 27,
    "GB": 22, "GE": 22, "GI": 23, "GL": 18, "GR": 27, "GT": 28, "HR": 21, "HU": 28,
    "IE": 22, "IL": 23, "IQ": 23, "IS": 26, "IT": 27, "JO": 30, "KW": 30, "KZ": 20,
    "LB": 28, "LC": 32, "LI": 21, "LT": 20, "LU": 20, "LV": 21, "LY": 25, "MC": 27,
    "MD": 24, "ME": 22, "MK": 19, "MR": 27, "MT": 31, "MU": 30, "NL": 18, "NO": 15,
    "PK": 24, "PL": 28, "PS": 29, "PT": 25, "QA": 29, "RO": 24, "RS": 22, "SA": 24,
    "SC": 31, "SE": 24, "SI": 19, "SK": 24, "SM": 27, "ST": 25, "SV": 28, "TL": 23,
    "TN": 24, "TR": 26, "UA": 29, "VA": 22, "VG": 24, "XK": 20,
}


def iban_valid(value):
    compact = re.sub(r"\s+", "", value).upper()
    if not re.fullmatch(r"[A-Z]{2}[0-9]{2}[A-Z0-9]{10,30}", compact):
        return False
    expected = IBAN_LENGTHS.get(compact[:2])
    if expected is not None and len(compact) != expected:
        return False
    rearranged = compact[4:] + compact[:4]
    numeric = "".join(str(ord(char) - 55) if char.isalpha() else char for char in rearranged)
    return int(numeric) % 97 == 1


def account_key_valid(account, bik, correspondent=False):
    """CBR 7-1-3 key of a 20-digit account against a 9-digit BIC.

    Returns None when the pair cannot be keyed (wrong lengths). The generator
    behind the public example does not produce valid keys, so this is evidence
    only and never a publication filter.
    """
    number, code = digits(account), digits(bik)
    if len(number) != 20 or len(code) != 9:
        return None
    conditional = ("0" + code[4:6]) if correspondent else code[6:9]
    # Validate all 23 positions including the existing key. Omitting digit 9
    # would shift every subsequent coefficient and ignore changes to the key.
    sequence = conditional + number
    weights = (7, 1, 3)
    return sum(int(char) * weights[index % 3] for index, char in enumerate(sequence)) % 10 == 0


def ip_valid(value):
    try:
        ipaddress.ip_address(value)
    except ValueError:
        return False
    return True


ISO_COUNTRIES = frozenset("""
AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ BA BB BD BE BF BG BH BI BJ BL BM BN BO BQ BR BS
BT BV BW BY BZ CA CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW CX CY CZ DE DJ DK DM DO DZ EC EE
EG EH ER ES ET FI FJ FK FM FO FR GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU GW GY HK HM
HN HR HT HU ID IE IL IM IN IO IQ IR IS IT JE JM JO JP KE KG KH KI KM KN KP KR KW KY KZ LA LB LC
LI LK LR LS LT LU LV LY MA MC MD ME MF MG MH MK ML MM MN MO MP MQ MR MS MT MU MV MW MX MY MZ
NA NC NE NF NG NI NL NO NP NR NU NZ OM PA PE PF PG PH PK PL PM PN PR PS PT PW PY QA RE RO RS RU
RW SA SB SC SD SE SG SH SI SJ SK SL SM SN SO SR SS ST SV SX SY SZ TC TD TF TG TH TJ TK TL TM TN
TO TR TT TV TW TZ UA UG UM US UY UZ VA VC VE VG VI VN VU WF WS YE YT ZA ZM ZW
""".split())


def swift_valid(value):
    code = value.upper()
    if not re.fullmatch(r"[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?", code):
        return False
    return code[4:6] in ISO_COUNTRIES


def card_bin_ok(number):
    """Known payment system prefixes: Mir, Visa, Mastercard, UnionPay."""
    prefix = int(number[:6])
    return (int(number[:4]) in range(2200, 2205) or number[0] == "4" or 510000 <= prefix <= 559999
            or 222100 <= prefix <= 272099 or number[:2] == "62")


def plate_region_ok(region):
    if len(region) == 2:
        return region != "00"
    return len(region) == 3 and region[0] in "127"
