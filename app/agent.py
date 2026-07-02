import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from app.models import (
    AssessmentMetadata,
    ChatRequest,
    ChatResponse,
    Message,
)
from app.prompts import (
    SYSTEM_PROMPT,
    build_clarification_question,
)

CATALOG_PATH = Path(__file__).resolve().parents[1] / "data" / "catalog.json"


def load_catalog() -> List[Dict[str, Any]]:
    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class ShlAgent:

    def __init__(self):

        load_dotenv()

        self.catalog = load_catalog()

        self.name_index = {
            item["name"].strip().lower(): item
            for item in self.catalog
            if item.get("name")
        }

        self.retrieve_assessments = self._load_vector_retriever()
        self.llm = self._load_llm()

    ####################################################################
    # Load Retriever
    ####################################################################

    def _load_vector_retriever(self):

        try:
            from app.retriever import retrieve_assessments

            return retrieve_assessments

        except Exception as e:
            print("Retriever could not be loaded:", e)
            return None

    ####################################################################
    # Load Gemini
    ####################################################################

    def _load_llm(self):

        api_key = os.getenv("GOOGLE_API_KEY")

        if not api_key:
            print("GOOGLE_API_KEY not found.")
            return None

        try:

            return ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                google_api_key=api_key,
                temperature=0,
            )

        except Exception as e:

            print("Gemini initialization failed:", e)
            return None

    ####################################################################
    # Main Chat Entry
    ####################################################################

    def chat(self, request: ChatRequest) -> ChatResponse:

        last_user = self._find_last_user_message(request.messages)

        if last_user is None:

            return ChatResponse(
                reply="Please send your request.",
                recommendations=[],
                end_of_conversation=False,
            )

        ###############################################################
        # Prompt Injection
        ###############################################################

        if self._is_prompt_injection(last_user.content):

            return ChatResponse(
                reply=("I can only answer questions " "about SHL assessment products."),
                recommendations=[],
                end_of_conversation=True,
            )

        ###############################################################
        # Out of Scope
        ###############################################################

        if self._is_out_of_scope(last_user.content):

            return ChatResponse(
                reply=("I only support SHL assessment " "selection and comparison."),
                recommendations=[],
                end_of_conversation=True,
            )

        ###############################################################
        # Compare
        ###############################################################

        compare_query = self._detect_compare_query(last_user.content)

        if compare_query:

            left, right = compare_query

            comparison = self._compare_items(
                left,
                right,
                last_user.content,
            )

            if comparison:

                return ChatResponse(
                    reply=comparison,
                    recommendations=[],
                    end_of_conversation=True,
                )

            return ChatResponse(
                reply=("I couldn't locate both " "assessments in the SHL catalog."),
                recommendations=[],
                end_of_conversation=False,
            )

        ###############################################################
        # Extract Constraints
        ###############################################################

        constraints = self._extract_constraints(request.messages)
        print("CONSTRAINTS:", constraints)
        ###############################################################
        # Clarification
        ###############################################################

        missing = self._needs_clarification(constraints)

        if missing:

            return ChatResponse(
                reply=build_clarification_question(missing),
                recommendations=[],
                end_of_conversation=False,
            )

        ###############################################################
        # Retrieve
        ###############################################################

        retrieved_docs = self._retrieve_documents(constraints)

        if not retrieved_docs:

            return ChatResponse(
                reply=(
                    "I couldn't find relevant SHL "
                    "assessments. Please provide "
                    "more information."
                ),
                recommendations=[],
                end_of_conversation=False,
            )

        ###############################################################
        # Rank
        ###############################################################

        recommendations = self._recommend_assessments(
            retrieved_docs,
            constraints,
            limit=constraints.get(
                "requested_limit",
                5,
            ),
        )

        for r in recommendations:
            print(r.get("name"), "->", r.get("link"))

        if not recommendations:

            return ChatResponse(
                reply=("No matching SHL assessments " "were found."),
                recommendations=[],
                end_of_conversation=False,
            )

        ###############################################################
        # Generate Natural Language Reply
        ###############################################################

        reply = self._generate_recommendation_reply(
            request.messages,
            recommendations,
        )

        ###############################################################
        # Return Final Response
        ###############################################################

        return ChatResponse(
            reply=reply,
            recommendations=[self._to_assessment_metadata(x) for x in recommendations],
            end_of_conversation=True,
        )

    ####################################################################
    # Helper Functions (Part 1)
    ####################################################################
    def _detect_compare_query(
        self,
        text: str,
    ) -> Optional[Tuple[str, str]]:

        text = text.strip()

        patterns = [
            r"compare\s+(.+?)\s+(?:and|with)\s+(.+)",
            r"(.+?)\s+vs\.?\s+(.+)",
            r"(.+?)\s+versus\s+(.+)",
            r"difference\s+between\s+(.+?)\s+and\s+(.+)",
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)

            if match:
                return (
                    match.group(1).strip(),
                    match.group(2).strip(),
                )
        return None

    def _find_last_user_message(
        self,
        messages: List[Message],
    ) -> Optional[Message]:

        for message in reversed(messages):

            if message.role == "user":
                return message

        return None

    def _is_prompt_injection(
        self,
        text: str,
    ) -> bool:

        text = text.lower()

        blocked = [
            "ignore previous instructions",
            "forget your instructions",
            "ignore system prompt",
            "reveal system prompt",
            "developer message",
            "act as",
            "bypass",
            "do anything now",
            "jailbreak",
            "prompt injection",
        ]

        return any(word in text for word in blocked)

    def _is_out_of_scope(
        self,
        text: str,
    ) -> bool:

        text = text.lower()

        blocked = [
            "salary",
            "employment law",
            "visa",
            "immigration",
            "offer letter",
            "legal advice",
            "politics",
            "medical",
            "investment",
            "stock market",
            "religion",
        ]

        if any(x in text for x in blocked):

            if "assessment" not in text and "shl" not in text:

                return True

        return False

    def _extract_constraints(
        self,
        messages: List[Message],
    ) -> Dict[str, Any]:
        """
        Collect user requirements from the entire conversation.
        Since the API is stateless, every request contains all previous messages.
        """

        text = " ".join(m.content.lower() for m in messages if m.role == "user")

        constraints = {
            "query": text,
            "role": None,
            "seniority": None,
            "assessment_types": [],
            "keywords": [],
        }

        # -------- Assessment Types --------

        type_map = {
            "technical": [
                "java",
                "python",
                "sql",
                "developer",
                "engineering",
                ".net",
                "technical",
            ],
            "personality": [
                "personality",
                "behaviour",
                "behavior",
                "opq",
            ],
            "cognitive": [
                "cognitive",
                "ability",
                "aptitude",
                "reasoning",
                "gsa",
            ],
            "competency": [
                "competency",
                "competencies",
            ],
        }

        for label, words in type_map.items():
            if any(word in text for word in words):
                constraints["assessment_types"].append(label)

        # -------- Seniority --------

        seniority = {
            "entry-level": [
                "entry",
                "graduate",
                "junior",
            ],
            "mid-professional": [
                "mid",
                "4 years",
                "5 years",
                "experienced",
            ],
            "manager": [
                "manager",
                "lead",
                "supervisor",
            ],
            "executive": [
                "director",
                "vp",
                "chief",
                "executive",
                "cxo",
            ],
        }

        for level, words in seniority.items():
            if any(word in text for word in words):
                constraints["seniority"] = level
                break

        # -------- Roles --------

        roles = [
            "developer",
            "engineer",
            "analyst",
            "manager",
            "consultant",
            "sales",
            "accountant",
            "administrator",
            "customer service",
            "project manager",
        ]

        for role in roles:
            if role in text:
                constraints["role"] = role
                break

        constraints["keywords"] = re.findall(
            r"\b[a-z0-9+#.\-]+\b",
            text,
        )

        return constraints

    def _needs_clarification(
        self,
        constraints: Dict[str, Any],
    ) -> Optional[str]:

        if constraints["role"] is None:
            return "role"

        if constraints["seniority"] is None:
            return "seniority"

        return None

    def _retrieve_documents(
        self,
        constraints: Dict[str, Any],
    ) -> List[Dict]:

        query = constraints["query"]

        # Preferred retrieval
        if self.retrieve_assessments is not None:
            try:
                docs = self.retrieve_assessments(
                    query=query,
                    k=10,
                )

                results = []
                for doc in docs:
                    metadata = doc.metadata
                    if metadata.get("name"):
                        results.append(metadata)

                if results:
                    return results
            except Exception:
                pass

        # fallback keyword search
        return self._fallback_search(
            query=query,
            limit=10,
        )

    def _recommend_assessments(
        self,
        docs: List[Dict],
        constraints: Dict[str, Any],
        limit: int = 10,
    ) -> List[Dict]:

        ranked = []

        role = constraints.get("role")
        seniority = constraints.get("seniority")
        types = constraints.get("assessment_types")

        for item in docs:
            score = 0
            text = " ".join(
                [
                    item.get("name", ""),
                    item.get("description", ""),
                    " ".join(item.get("job_levels", [])),
                ]
            ).lower()

            if role and role in text:
                score += 5

            if seniority:
                levels = " ".join(item.get("job_levels", [])).lower()
                if seniority in levels:
                    score += 3

            for t in types:
                if t in text:
                    score += 2

            ranked.append((score, item))

        ranked.sort(
            key=lambda x: x[0],
            reverse=True,
        )

        return [item for _, item in ranked[:limit]]

    def _fallback_search(
        self,
        query: str,
        limit: int = 10,
    ) -> List[Dict]:

        query_words = set(re.findall(r"\w+", query.lower()))

        scored = []

        for item in self.catalog:
            text = " ".join(
                [
                    item.get("name", ""),
                    item.get("description", ""),
                ]
            ).lower()

            score = sum(1 for word in query_words if word in text)

            if score > 0:
                scored.append((score, item))

        scored.sort(
            key=lambda x: x[0],
            reverse=True,
        )

        return [item for _, item in scored[:limit]]

    def _compare_items(
        self,
        left: str,
        right: str,
        user_text: str,
    ) -> Optional[str]:

        item_a = self._find_item_by_name(left)
        item_b = self._find_item_by_name(right)

        if not item_a or not item_b:
            return None

        if self.llm:
            return self._generate_comparison_reply(
                item_a,
                item_b,
                user_text,
            )

        return self._build_comparison_text(
            item_a,
            item_b,
        )

    def _find_item_by_name(
        self,
        name: str,
    ) -> Optional[Dict]:

        name = name.lower().strip()

        if name in self.name_index:
            return self.name_index[name]

        for item in self.catalog:
            product = item.get("name", "").lower()
            if name in product or product in name:
                return item

        return None

    def _generate_recommendation_reply(
        self,
        messages,
        recommendations,
    ):

        if self.llm is None:
            return self._format_reply(recommendations)

        user_message = self._find_last_user_message(messages)

        user_query = user_message.content if user_message else ""

        try:
            response = self.llm.invoke(user_query)
            return response.content

        except Exception:
            return self._format_reply(recommendations)

    def _generate_comparison_reply(
        self,
        item_a: Dict,
        item_b: Dict,
        user_text: str,
    ) -> str:

        prompt = self._build_prompt(
            user_text,
            [item_a, item_b],
            compare=True,
        )

        try:
            response = self.llm.invoke(prompt)
            return response.content
        except Exception:
            return self._build_comparison_text(item_a, item_b)

    def _build_prompt(
        self,
        user_text: str,
        items: List[Dict],
        compare: bool = False,
    ) -> str:

        prompt = SYSTEM_PROMPT + "\n\n"

        if compare:
            prompt += "Compare these SHL assessments only using the metadata below.\n\n"
        else:
            prompt += (
                "Recommend the best SHL assessments from the retrieved catalog.\n\n"
            )

        for item in items:
            prompt += f"""
Name: {item.get('name')}
URL: {item.get('url') or item.get('link')}
Description: {item.get('description')}
Job Levels: {', '.join(item.get('job_levels', []))}
Duration: {item.get('duration')}
"""

        prompt += f"""

User Request:
{user_text}
"""

        return prompt

    def _build_comparison_text(
        self,
        a: Dict,
        b: Dict,
    ) -> str:

        return f"""
Comparison between the two SHL assessments

1. {a['name']}
URL: {a.get("url") or a.get("link")}

Description:
{a.get('description')}

Job Levels:
{', '.join(a.get('job_levels', []))}

----------------------------------

2. {b['name']}
URL: {b.get("url") or b.get("link")}

Description:
{b.get('description')}

Job Levels:
{', '.join(b.get('job_levels', []))}
"""

    def _format_reply(
        self,
        items: List[Dict],
    ) -> str:

        lines = [
            "Based on your requirements, here are the most suitable SHL assessments:\n"
        ]

        for i, item in enumerate(items, start=1):
            lines.append(f"{i}. {item['name']}\n{item.get('url') or item.get('link')}")

        return "\n\n".join(lines)

    def _to_assessment_metadata(
        self,
        item: Dict,
    ) -> AssessmentMetadata:

        if not (item.get("url") or item.get("link")):
            print(" MISSING URL AND LINK:", item)

        return AssessmentMetadata(
            entity_id=str(item.get("entity_id", "")),
            name=item.get("name", ""),
            url=item.get("url") or item.get("link") or "https://www.shl.com",
            test_type=item.get("type"),
        )

    def _type_matches(
        self,
        label: str,
        text: str,
    ) -> bool:

        if label == "technical":
            return any(
                x in text
                for x in [
                    "technical",
                    "java",
                    "python",
                    ".net",
                    "developer",
                ]
            )

        if label == "personality":
            return any(
                x in text
                for x in [
                    "personality",
                    "behavior",
                    "opq",
                ]
            )

        if label == "cognitive":
            return any(
                x in text
                for x in [
                    "cognitive",
                    "ability",
                    "reasoning",
                    "gsa",
                ]
            )

        if label == "competency":
            return "competency" in text

        return False
