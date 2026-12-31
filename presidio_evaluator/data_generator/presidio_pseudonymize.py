import warnings

from faker.providers import BaseProvider
from presidio_analyzer import RecognizerResult
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

from presidio_evaluator.data_generator.faker_extensions import (
    NationalityProvider,
    ReligionProvider,
    SentenceFaker,
    UsDriverLicenseProvider,
)


class _PresidioEntityProvider(BaseProvider):
    """Fake values for Presidio entity types Faker has no provider for."""

    def us_bank_number(self) -> str:
        return self.numerify("############")

    def us_passport(self) -> str:
        return self.generator.passport_number()

    def medical_license(self) -> str:
        return self.bothify("??######")

    def crypto(self) -> str:
        # Wallet-address-like: "bc1" plus 38 bech32 characters
        alphabet = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
        return "bc1" + "".join(self.random_choices(alphabet, length=38))

    def us_itin(self) -> str:
        # ITINs start with 9 and have 7 or 8 as the fourth digit
        fourth_digit = self.random_element([7, 8])
        return self.numerify(f"9##-{fourth_digit}#-####")


class PresidioPseudonymization(SentenceFaker):
    def __init__(self, map_to_presidio_entities: bool = True, **kwargs) -> None:
        """
        Create pseudoanoymized data using Presidio by identifying real entities
        and replacing them with fake ones.
        :param kwargs: kwargs for PresidioDataGenerator
        :param map_to_presidio_entities:
        Whether to creating a mapping between Faker's providers and Presidio's entities
        """

        super().__init__(**kwargs)
        if map_to_presidio_entities:
            # Template placeholders are looked up in lower case. PHONE_NUMBER,
            # URL and DATE_TIME already match Faker providers of the same name.
            self.add_provider_alias("name", "person")
            self.add_provider_alias("ipv4", "ip_address")
            self.add_provider_alias("company", "organization")
            self.add_provider_alias("country", "location")
            self.add_provider_alias("credit_card_number", "credit_card")
            self.add_provider_alias("iban", "iban_code")
            self.add_provider_alias("ssn", "us_ssn")
            self.add_provider_alias("email", "email_address")
            # Providers that exist in this repo but are not registered by
            # default; NRP (nationality/religion/political group) is sampled
            # as a nationality
            self.add_provider(NationalityProvider)
            self.add_provider(ReligionProvider)
            self.add_provider(UsDriverLicenseProvider)
            self.add_provider_alias("nationality", "nrp")
            self.add_provider(_PresidioEntityProvider)

    def pseudonymize(
        self,
        original_text: str,
        presidio_response: list[RecognizerResult],
        count: int,
    ):
        """

        :param original_text: str containing the original text
        :param presidio_response: list of results from Presidio, to be used to know where entities are
        :param count: number of perturbations to return
        :return: List[str] with fake perturbations of original text

        Entity types with no Faker formatter are left unchanged, with a
        warning, instead of raising. Literal ``{{...}}`` in the original
        text is preserved as-is and is not treated as a template.
        """

        presidio_response = sorted(presidio_response, key=lambda resp: resp.start)

        known, unknown_types = [], []
        for resp in presidio_response:
            if hasattr(self, resp.entity_type.lower()):
                known.append(resp)
            elif resp.entity_type not in unknown_types:
                unknown_types.append(resp.entity_type)
        for entity_type in unknown_types:
            warnings.warn(
                f"No Faker formatter for entity type {entity_type!r}; "
                "leaving it unchanged. Add a provider or an alias to "
                "pseudonymize it.",
                stacklevel=2,
            )

        # Escape literal braces in the original text with sentinel
        # characters (one for one, so entity offsets do not move), so that
        # e.g. "Use {{name}} as template" survives template parsing
        sentinels = [
            chr(code)
            for code in range(0xE000, 0xF900)
            if chr(code) not in original_text
        ][:2]
        escaped_text = original_text.replace("{", sentinels[0]).replace(
            "}", sentinels[1]
        )

        # Replace each entity with a {{ENTITY_TYPE}} placeholder directly,
        # so "<" and ">" in the original text are left as they are
        operators = {
            resp.entity_type: OperatorConfig(
                "replace", {"new_value": "{{" + resp.entity_type + "}}"}
            )
            for resp in known
        }
        anonymizer_engine = AnonymizerEngine()
        anonymized_result = anonymizer_engine.anonymize(
            text=escaped_text,
            analyzer_results=known,
            operators=operators,
        )

        templated_text = anonymized_result.text
        fake_texts = [
            self.parse(templated_text, add_spans=False)
            .replace(sentinels[0], "{")
            .replace(sentinels[1], "}")
            for _ in range(count)
        ]
        return fake_texts
