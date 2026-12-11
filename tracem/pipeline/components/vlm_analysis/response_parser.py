#!/usr/bin/env python3
"""
Enhanced Response Parser

Comprehensive parser for dermoscopic analysis responses with advanced categorization.
Consolidates all parsing functionality into a single, maintainable module.
"""

import json
from pathlib import Path
import re
from typing import Dict, List, Any, Optional, Tuple
import argparse
from datetime import datetime


class ResponseParser:
    """
    Parser for VLM responses with comprehensive analysis.
    Provides structured parsing, validation, and advanced categorization.
    """

    def __init__(self):
        # Dermoscopic vocabularies from prompt template
        self.DIAGNOSIS_CATEGORIES = [
            "Melanoma In Situ", "Melanoma In Situ / Severely Dysplastic Nevus",
            "Melanoma (Invasive)", "Nevus (Benign)", "Dysplastic/Atypical Nevus",
            "Solar Lentigo Seborrheic Keratosis LPLK Group",
            "Solar Lentigo / Seborrheic Keratosis / LPLK Group",
            "Ink Spot Lentigo",
            "Basal Cell Carcinoma (BCC)", "Pigmented Intraepithelial Carcinoma Group",
            "Squamous Cell Carcinoma (SCC)", "Hemangioma Hemorrhage Group",
            "Hemangioma / Hemorrhage Group",
            "Dermatofibroma", "Actinic Keratosis", "Other Lesions"
        ]
        
        self.MANAGEMENT_RECOMMENDATIONS = [
            "No intervention - Routine follow-up (> 12 months)",
            "Long-term monitoring (> 6 months)",
            "Short-term monitoring (3 months)",
            "Immediate action: Biopsy or Excision",
            "Referral to specialist"
        ]
        
        self.COLORS = ["black", "blue", "white", "brown", "red", "pink", "gray", "yellow", "green"]
        
        self.DIAGNOSIS_NORMALIZATION = {
            "common nevus": "Nevus (Benign)",
            "dysplastic": "Dysplastic/Atypical Nevus",
            "atypical nevus": "Dysplastic/Atypical Nevus",
            "melanoma in situ / severely dysplastic": "Melanoma In Situ / Severely Dysplastic Nevus",
            "severely dysplastic": "Melanoma In Situ / Severely Dysplastic Nevus",
            "melanoma": "Melanoma (Invasive)",
            "seborrheic keratosis": "Solar Lentigo Seborrheic Keratosis LPLK Group",
            "solar lentigo": "Solar Lentigo Seborrheic Keratosis LPLK Group",
            "hemangioma": "Hemangioma Hemorrhage Group",
            "basal cell carcinoma": "Basal Cell Carcinoma (BCC)",
            "squamous cell carcinoma": "Squamous Cell Carcinoma (SCC)"
        }
        
        self.PATTERN_CATEGORIES = {
            'structured': ['reticular', 'globular', 'cobblestone', 'negative-network'],
            'specialized': ['starburst', 'radial-streaking', 'spoke-wheel'],
            'unstructured': ['homogeneous', 'structureless'],
            'complex': ['multicomponent']
        }
        
        self.MANAGEMENT_URGENCY_LEVELS = {
            'routine': ['No intervention - Routine follow-up (> 12 months)', 'No intervention needed - routine follow-up'],
            'monitoring': [
                'Long-term monitoring (> 6 months)', 
                'Short-term monitoring (3 months)',
                'Photography and monitoring in 3-6 months',
                'Dermoscopic monitoring with short interval (3 months)'
            ],
            'intervention': [
                'Immediate action: Biopsy or Excision', 
                'Referral to specialist',
                'Biopsy recommended (excisional/punch/shave)',
                'Urgent excision with margins'
            ]
        }
        
        # Legacy compatibility
        self.allowed_diagnosis_categories = self.DIAGNOSIS_CATEGORIES
        self.allowed_management_recommendations = self.MANAGEMENT_RECOMMENDATIONS

    def fix_malformed_xml(self, response_text: str) -> str:
        """Fix malformed XML by adding missing closing tags."""
        fixed_text = response_text

        # Normalize known tag-name typos before any other processing
        _tag_typos = {
            "MANAGEMENT_RECOMMENDMENT": "MANAGEMENT_RECOMMENDATION",
            "DIFERENTIAL_DIAGNOSIS": "DIFFERENTIAL_DIAGNOSIS",
        }
        for wrong, correct in _tag_typos.items():
            fixed_text = fixed_text.replace(f"<{wrong}>", f"<{correct}>")
            fixed_text = fixed_text.replace(f"</{wrong}>", f"</{correct}>")

        # Define the expected XML sections in order from prompt template
        expected_sections = [
            "VISUAL_FEATURES",
            "DIFFERENTIAL_STRUCTURES",
            "DIFFERENTIAL_DIAGNOSIS",
            "DIAGNOSTIC_REASONING",
            "CLINICAL_ASSESSMENT",
            "MANAGEMENT_RECOMMENDATION",
            "VQA_RESPONSES",
            "ADDITIONAL_NOTES",
            "DERM7PT_FEATURES",
            "DERM7PT_GROUPED_FEATURES",
        ]
        
        # Check each section and fix missing closing tags
        for i, section in enumerate(expected_sections):
            start_tag = f"<{section}>"
            end_tag = f"</{section}>"
            
            # Find start tag position
            start_pos = fixed_text.find(start_tag)
            if start_pos == -1:
                continue  # Section not found
                
            # Find end tag position
            end_pos = fixed_text.find(end_tag, start_pos)
            if end_pos != -1:
                continue  # Closing tag already exists
                
            # Missing closing tag - find where to insert it
            # Look for the start of the next section or end of text
            next_section_pos = len(fixed_text)  # Default to end of text
            
            for j in range(i + 1, len(expected_sections)):
                next_start_tag = f"<{expected_sections[j]}>"
                next_pos = fixed_text.find(next_start_tag, start_pos)
                if next_pos != -1:
                    next_section_pos = next_pos
                    break
            
            # Find the content between this section's start and the next section
            content_start = start_pos + len(start_tag)
            content_text = fixed_text[content_start:next_section_pos]
            
            # Find the end of actual content (last non-whitespace)
            content_text_stripped = content_text.rstrip()
            if content_text_stripped:
                # Insert closing tag after the actual content
                insertion_point = content_start + len(content_text_stripped)
                # Add some formatting
                fixed_text = fixed_text[:insertion_point] + f"\n{end_tag}\n\n" + fixed_text[next_section_pos:]
            else:
                # No content found, insert empty closing tag
                insertion_point = content_start
                fixed_text = fixed_text[:insertion_point] + f"\n{end_tag}\n\n" + fixed_text[next_section_pos:]
            
        return fixed_text

    def extract_xml_section(self, response: str, tag: str) -> Optional[str]:
        """Extract content from XML tag with robust handling of malformed XML."""
        pattern = f'<{tag}>(.*?)</{tag}>'
        match = re.search(pattern, response, re.DOTALL)
        return match.group(1).strip() if match else None

    def extract_markdown_section(self, response: str, headings: List[str]) -> Optional[str]:
        """Extract a markdown-style section body bounded by bold section headings."""
        heading_pattern = "|".join(re.escape(h) for h in headings)
        start_match = re.search(
            rf"(?im)^\s*(?:\*\*)?(?:Step\s+\d+\s*:\s*)?(?:{heading_pattern})(?:\*\*)?\s*$",
            response,
        )
        if not start_match:
            return None

        body_start = start_match.end()
        next_match = re.search(
            r"(?im)^\s*(?:\*\*)?(?:Step\s+\d+\s*:\s*)?[A-Za-z][A-Za-z0-9 /_-]*(?:\*\*)?\s*$",
            response[body_start:],
        )
        body_end = body_start + next_match.start() if next_match else len(response)
        section_body = response[body_start:body_end].strip()
        return section_body or None

    def normalize_markdown_line(self, line: str) -> str:
        line = line.strip()
        line = re.sub(r"^[*\-+]\s*", "", line)
        line = line.replace("**", "")
        line = line.replace("__", "")
        return line.strip()

    def extract_confidence_percentage(self, text: str) -> Optional[int]:
        """Extract confidence percentage from text."""
        patterns = [
            r'confidence[:\s]*(\d+)%',
            r'(\d+)%',
            r'confidence[:\s]*(\d+)',
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    return int(match.group(1))
                except ValueError:
                    continue
        return None

    def normalize_diagnosis_name(self, diagnosis: str) -> str:
        """Normalize diagnosis to standard categories."""
        if not diagnosis:
            return "Other Lesions"
        
        diagnosis_clean = diagnosis.strip()
        if not diagnosis_clean or diagnosis_clean.lower() == 'unknown':
            return "Other Lesions"
        
        # Check if already normalized
        if diagnosis_clean in self.DIAGNOSIS_CATEGORIES:
            return diagnosis_clean
            
        # Apply normalization mapping
        diagnosis_lower = diagnosis_clean.lower()
        for key, value in self.DIAGNOSIS_NORMALIZATION.items():
            if key in diagnosis_lower:
                return value
                
        # Handle melanoma variants
        if 'melanoma' in diagnosis_lower:
            if 'severely dysplastic' in diagnosis_lower or (
                    'situ' in diagnosis_lower and 'dysplastic' in diagnosis_lower):
                return "Melanoma In Situ / Severely Dysplastic Nevus"
            elif 'situ' in diagnosis_lower or 'in situ' in diagnosis_lower:
                return "Melanoma In Situ"
            else:
                return "Melanoma (Invasive)"

        if 'dysplastic' in diagnosis_lower or 'atypical nevus' in diagnosis_lower:
            return "Dysplastic/Atypical Nevus"
        
        return "Other Lesions"

    def categorize_management_recommendation(self, recommendation: str) -> Dict[str, Any]:
        """Categorize management recommendation by urgency."""
        result = {
            'urgency_level': 'unknown',
            'category': 'other',
            'intervention_required': False,
            'follow_up_timeframe': None
        }
        
        if not recommendation:
            return result
            
        rec_lower = recommendation.lower().strip()

        if "biopsy" in rec_lower or "excision" in rec_lower:
            result['urgency_level'] = 'intervention'
            result['intervention_required'] = True
            return result
        if "short-term monitoring" in rec_lower or "3 months" in rec_lower:
            result['urgency_level'] = 'monitoring'
            result['follow_up_timeframe'] = '3 months'
            return result
        if "long-term monitoring" in rec_lower or "> 6 months" in rec_lower:
            result['urgency_level'] = 'monitoring'
            result['follow_up_timeframe'] = '> 6 months'
            return result
        if "routine follow-up" in rec_lower or "no intervention" in rec_lower:
            result['urgency_level'] = 'routine'
            return result
        
        for urgency, rec_list in self.MANAGEMENT_URGENCY_LEVELS.items():
            for allowed_rec in rec_list:
                if rec_lower == allowed_rec.lower():
                    result['urgency_level'] = urgency
                    result['intervention_required'] = urgency == 'intervention'
                    if urgency == 'monitoring':
                        if '3-6 months' in allowed_rec:
                            result['follow_up_timeframe'] = '3-6 months'
                        else:
                            result['follow_up_timeframe'] = '3 months'
                    return result
        
        return result

    def parse_response(self, response_text: str, prompt_version: str = None) -> Dict[str, Any]:
        """Parse a complete response with comprehensive analysis."""
        result = {
            "parsing_success": True,
            "response_type": "dermoscopic_analysis",
            "prompt_version": prompt_version,
            "visual_features": {},
            "derm7pt_features": {},
            "derm7pt_grouped_features": {},
            "differential_structures": {},
            "differential_diagnosis": {},
            "diagnostic_reasoning": None,
            "clinical_assessment": None,
            "management_recommendation": {},
            "vqa_responses": {},
            "additional_notes": None,
            "format_compliance": {
                "has_visual_features": False,
                "has_differential_structures": False,
                "has_differential_diagnosis": False,
                "has_diagnostic_reasoning": False,
                "has_clinical_assessment": False,
                "has_management_recommendation": False,
                "has_vqa_responses": False,
                "has_additional_notes": False,
                "has_derm7pt_features": False,
                "has_derm7pt_grouped_features": False,
                "proper_xml_format": True,
                "visual_features_compliant": False,
                "diagnosis_format_compliant": False,
                "benchmark_blocks_compliant": False
            },
            "comprehensive_analysis": {},
            "validation_summary": {
                "overall_valid": True,
                "critical_issues": [],
                "warnings": [],
                "format_issues": []
            },
            "parsing_issues": []
        }
        
        if not response_text:
            result["parsing_success"] = False
            result["parsing_issues"].append("Empty response")
            return result
        
        # Handle XML code block wrapping (common with GPT models)
        if "```xml" in response_text and "```" in response_text:
            # Extract content between ```xml and ```
            xml_match = re.search(r'```xml\s*(.*?)\s*```', response_text, re.DOTALL)
            if xml_match:
                response_text = xml_match.group(1).strip()
                result["parsing_issues"].append("Removed XML code block wrapping")

        # Remove markdown heading markers before XML tags (e.g., "### <VISUAL_FEATURES>")
        cleaned = re.sub(r'^\s*#+\s*(<[^>]+>)', r'\1', response_text, flags=re.MULTILINE)
        if cleaned != response_text:
            response_text = cleaned
            result["parsing_issues"].append("Removed markdown heading markers before tags")

        # Remove FINAL_CHECKLIST blocks if present (not part of the schema)
        cleaned = re.sub(r"<FINAL_CHECKLIST>.*?</FINAL_CHECKLIST>", "", response_text, flags=re.DOTALL)
        if cleaned != response_text:
            response_text = cleaned
            result["parsing_issues"].append("Removed FINAL_CHECKLIST block")
        
        # Fix malformed XML (missing closing tags) before extraction
        original_text = response_text
        response_text = self.fix_malformed_xml(response_text)
        if response_text != original_text:
            result["parsing_issues"].append("Fixed malformed XML (added missing closing tags)")
        
        # Extract XML sections
        visual_features_text = self.extract_xml_section(response_text, "VISUAL_FEATURES")
        diff_structures_text = self.extract_xml_section(response_text, "DIFFERENTIAL_STRUCTURES")
        derm7pt_features_text = self.extract_xml_section(response_text, "DERM7PT_FEATURES")
        derm7pt_grouped_text = self.extract_xml_section(response_text, "DERM7PT_GROUPED_FEATURES")

        diff_diag_text = self.extract_xml_section(response_text, "DIFFERENTIAL_DIAGNOSIS")
        if not diff_diag_text:
            # potential typo from online model
            diff_diag_text = self.extract_xml_section(response_text, "DIFERENTIAL_DIAGNOSIS")

        diagnostic_reasoning = self.extract_xml_section(response_text, "DIAGNOSTIC_REASONING")
        clinical_assessment = self.extract_xml_section(response_text, "CLINICAL_ASSESSMENT")
        management_rec = self.extract_xml_section(response_text, "MANAGEMENT_RECOMMENDATION")
        vqa_responses = self.extract_xml_section(response_text, "VQA_RESPONSES")
        additional_notes = self.extract_xml_section(response_text, "ADDITIONAL_NOTES")

        # Fallback: detect refusal / non-compliant output and fill sections with "none"
        all_missing = (
            visual_features_text is None
            and diff_structures_text is None
            and diff_diag_text is None
            and diagnostic_reasoning is None
            and clinical_assessment is None
            and management_rec is None
            and vqa_responses is None
            and additional_notes is None
        )
        if all_missing:
            refusal_markers = [
                "i'm not able to provide",
                "i cannot provide",
                "i can't provide",
                "cannot provide a diagnosis",
                "not able to provide a diagnosis",
                "as a large language model",
                "cannot visually examine",
                "not possible to visually",
            ]
            lower = response_text.lower()
            if any(m in lower for m in refusal_markers):
                result["parsing_issues"].append("Detected refusal/non-compliant output; filled sections with 'none'")
                visual_features_text = "none"
                diff_structures_text = "none"
                diff_diag_text = "none"
                diagnostic_reasoning = "none"
                clinical_assessment = "none"
                management_rec = "none"
                vqa_responses = "none"
                additional_notes = "none"
            else:
                visual_features_text = self.extract_markdown_section(response_text, ["Visual Features"])
                diff_structures_text = self.extract_markdown_section(response_text, ["Differential Structures"])
                derm7pt_features_text = self.extract_markdown_section(response_text, ["Derm7pt Features", "Derm7PT Features"])
                derm7pt_grouped_text = self.extract_markdown_section(response_text, ["Derm7pt Grouped Features", "Derm7PT Grouped Features"])
                diff_diag_text = self.extract_markdown_section(response_text, ["Differential Diagnosis"])
                diagnostic_reasoning = self.extract_markdown_section(response_text, ["Diagnostic Reasoning"])
                clinical_assessment = self.extract_markdown_section(response_text, ["Clinical Assessment"])
                management_rec = self.extract_markdown_section(response_text, ["Management Recommendation"])
                vqa_responses = self.extract_markdown_section(response_text, ["VQA Response", "VQA Responses"])
                additional_notes = self.extract_markdown_section(response_text, ["Additional Notes"])
                if any([
                    visual_features_text,
                    diff_structures_text,
                    derm7pt_features_text,
                    derm7pt_grouped_text,
                    diff_diag_text,
                    diagnostic_reasoning,
                    clinical_assessment,
                    management_rec,
                    vqa_responses,
                    additional_notes,
                ]):
                    result["parsing_issues"].append("Recovered sections from markdown headings")

        # Parse sections
        result["format_compliance"]["has_visual_features"] = visual_features_text is not None
        result["format_compliance"]["has_differential_structures"] = diff_structures_text is not None
        result["format_compliance"]["has_derm7pt_features"] = derm7pt_features_text is not None
        result["format_compliance"]["has_derm7pt_grouped_features"] = derm7pt_grouped_text is not None
        result["format_compliance"]["has_differential_diagnosis"] = diff_diag_text is not None
        result["format_compliance"]["has_diagnostic_reasoning"] = diagnostic_reasoning is not None
        result["format_compliance"]["has_clinical_assessment"] = clinical_assessment is not None
        result["format_compliance"]["has_management_recommendation"] = management_rec is not None
        result["format_compliance"]["has_vqa_responses"] = vqa_responses is not None
        result["format_compliance"]["has_additional_notes"] = additional_notes is not None

        # Parse differential structures (v2/v3 prompts only)
        if diff_structures_text:
            result["differential_structures"] = self.parse_differential_structures(diff_structures_text)

        if derm7pt_features_text:
            result["derm7pt_features"] = self.parse_derm7pt_features(derm7pt_features_text)
        if derm7pt_grouped_text:
            result["derm7pt_grouped_features"] = self.parse_derm7pt_grouped_features(derm7pt_grouped_text)

        if result.get("derm7pt_features") and result.get("derm7pt_grouped_features"):
            self.backfill_grouped_derm7pt_features(result["derm7pt_features"], result["derm7pt_grouped_features"])

        # Parse differential diagnosis
        if diff_diag_text:
            result["differential_diagnosis"] = self.parse_differential_diagnosis(diff_diag_text)
            result["format_compliance"]["diagnosis_format_compliant"] = len(result["differential_diagnosis"].get("diagnoses", [])) == 3

        # Parse management recommendation
        if management_rec:
            rec_clean = management_rec.strip()
            result["management_recommendation"] = {
                "recommendation": rec_clean,
                "categorization": self.categorize_management_recommendation(rec_clean)
            }

        # Parse VQA responses if present
        if vqa_responses:
            result["vqa_responses"] = self.parse_vqa_responses(vqa_responses)

        # Store other sections
        result["diagnostic_reasoning"] = diagnostic_reasoning
        result["clinical_assessment"] = clinical_assessment
        result["additional_notes"] = additional_notes

        # Comprehensive visual features parsing (all 14 fields)
        if visual_features_text:
            result["visual_features"] = self.parse_visual_features_comprehensive(visual_features_text)
            result["format_compliance"]["visual_features_compliant"] = True

        benchmark_fields = result.get("derm7pt_features", {}).get("fields", {}) or {}
        grouped_fields = result.get("derm7pt_grouped_features", {}).get("fields", {}) or {}
        has_exact_values = any(value is not None for value in benchmark_fields.values())
        has_grouped_values = any(value is not None for value in grouped_fields.values())
        result["format_compliance"]["benchmark_blocks_compliant"] = (
            result["format_compliance"]["has_visual_features"]
            and result["format_compliance"]["has_derm7pt_features"]
            and result["format_compliance"]["has_derm7pt_grouped_features"]
            and has_exact_values
            and has_grouped_values
        )

        if str(prompt_version or "").lower() in {"v8", "v8b", "v9", "v10", "v11", "v12", "v13"}:
            if not result["format_compliance"]["benchmark_blocks_compliant"]:
                result["parsing_success"] = False
                result["parsing_issues"].append("Missing or non-parseable benchmark blocks")

        # Generate comprehensive analysis
        result["comprehensive_analysis"] = self.generate_comprehensive_analysis(result)
        
        return result

    def parse_differential_structures(self, text: str) -> Dict[str, Any]:
        """Parse DIFFERENTIAL_STRUCTURES section (v2/v3 prompts).

        Expected format per line:
            1. Pigment Network (...) – present
            2. Structureless Areas (...) – absent
            ...
        Returns a dict with each structure's presence flag and a computed D-score.
        """
        structure_keys = [
            "pigment_network",
            "structureless_areas",
            "branched_streaks",
            "dots",
            "globules",
        ]
        presence = {k: False for k in structure_keys}

        lines = [self.normalize_markdown_line(l) for l in text.strip().split('\n') if l.strip()]
        for i, line in enumerate(lines):
            normalized = re.sub(r"^\d+\.\s*", "", line)
            bare_value = normalized.strip().lower()
            if i < len(structure_keys) and bare_value in {"present", "absent"}:
                presence[structure_keys[i]] = bare_value == "present"
                continue
            explicit_match = re.match(r"(.+?)\s*[:–-]\s*(present|absent)\s*$", normalized, re.IGNORECASE)
            if explicit_match:
                raw_key = explicit_match.group(1).strip().lower()
                raw_value = explicit_match.group(2).lower()
                key_aliases = {
                    "pigment network": "pigment_network",
                    "structureless areas": "structureless_areas",
                    "branched streaks": "branched_streaks",
                    "dots": "dots",
                    "globules": "globules",
                }
                key = key_aliases.get(raw_key)
                if key:
                    presence[key] = raw_value == "present"
                    continue

            if i < len(structure_keys):
                key = structure_keys[i]
                value_match = re.search(r'[:–-]\s*(present|absent)\s*$', normalized, re.IGNORECASE)
                if value_match:
                    presence[key] = value_match.group(1).lower() == "present"
                    continue

            # Llama sometimes echoes Derm7pt labels in this section instead of present/absent.
            derm7pt_like_match = re.match(r"(.+?)\s*[:–-]\s*(.+)$", normalized)
            if derm7pt_like_match and i < len(structure_keys):
                raw_value = derm7pt_like_match.group(2).strip().lower()
                if raw_value:
                    presence[structure_keys[i]] = raw_value not in {"absent", "none", "unknown", "not observed"}

        d_count = max(1, sum(presence.values())) if any(presence.values()) else 1
        return {
            "structures": presence,
            "d_count": d_count,
            "d_score_contribution": round(d_count * 0.5, 2),
            "raw_text": text,
        }

    def normalize_derm7pt_value(self, key: str, raw_value: str) -> Optional[str]:
        value = raw_value.strip().lower()
        value = re.sub(r"^\[\s*(.*?)\s*\]$", r"\1", value)
        value = re.sub(r"\s+", " ", value)
        value = value.replace("_", " ")

        common_aliases = {
            "none": "absent",
            "not present": "absent",
            "not seen": "absent",
            "not observed": "absent",
            "no": "absent",
            "yes": "present",
            "linear-irregular": "linear irregular",
        }
        value = common_aliases.get(value, value)

        field_aliases = {
            "pigment_network": {
                "present": "typical",
            },
            "streaks": {
                "present": "regular",
            },
            "pigmentation": {
                "regular": "diffuse regular",
                "irregular": "diffuse irregular",
            },
            "regression_structures": {},
            "dots_and_globules": {
                "present": "regular",
            },
            "blue_whitish_veil": {},
            "vascular_structures": {
                "comma-shaped": "comma",
            },
        }
        value = field_aliases.get(key, {}).get(value, value)

        allowed_values = {
            "pigment_network": {"absent", "typical", "atypical"},
            "streaks": {"absent", "regular", "irregular"},
            "pigmentation": {"absent", "diffuse regular", "localized regular", "diffuse irregular", "localized irregular"},
            "regression_structures": {"absent", "blue areas", "white areas", "combinations"},
            "dots_and_globules": {"absent", "regular", "irregular"},
            "blue_whitish_veil": {"absent", "present"},
            "vascular_structures": {"absent", "arborizing", "comma", "dotted", "hairpin", "linear irregular", "within regression", "wreath"},
        }
        if value in allowed_values[key]:
            return value
        return None

    def _extract_derm7pt_xml_pairs(self, text: str, label_map: Dict[str, str]) -> Dict[str, str]:
        fields: Dict[str, str] = {}
        for tag, raw_value in re.findall(r"<([A-Za-z0-9_]+)>\s*(.*?)\s*</\1>", text, flags=re.DOTALL):
            normalized_tag = tag.strip().lower().replace("_", " ")
            key = label_map.get(normalized_tag)
            if key:
                fields[key] = re.sub(r"\s+", " ", raw_value.strip().lower())
        return fields

    def parse_derm7pt_features(self, text: str) -> Dict[str, Any]:
        """Parse optional DERM7PT_FEATURES benchmark section."""
        fields = {
            "pigment_network": None,
            "streaks": None,
            "pigmentation": None,
            "regression_structures": None,
            "dots_and_globules": None,
            "blue_whitish_veil": None,
            "vascular_structures": None,
        }
        label_map = {
            "pigment network": "pigment_network",
            "streaks": "streaks",
            "pigmentation": "pigmentation",
            "regression structures": "regression_structures",
            "dots and globules": "dots_and_globules",
            "blue whitish veil": "blue_whitish_veil",
            "vascular structures": "vascular_structures",
        }
        field_order = [
            "pigment_network",
            "streaks",
            "pigmentation",
            "regression_structures",
            "dots_and_globules",
            "blue_whitish_veil",
            "vascular_structures",
        ]
        ordered_values = []

        xml_fields = self._extract_derm7pt_xml_pairs(text, label_map)
        for key, raw_value in xml_fields.items():
            normalized_value = self.normalize_derm7pt_value(key, raw_value)
            if normalized_value is not None:
                fields[key] = normalized_value
            elif raw_value in {"white-present", "blue-only", "other"}:
                fields[key] = None
            else:
                fields[key] = raw_value

        for raw_line in text.strip().splitlines():
            line = self.normalize_markdown_line(raw_line)
            if not line:
                continue
            line = re.sub(r"^\d+\.\s*", "", line)
            match = re.match(r"(.+?)\s*[:–-]\s*(.+)$", line)
            if not match:
                if line:
                    ordered_values.append(line.strip())
                continue
            raw_key = match.group(1).strip().lower()
            raw_value = match.group(2).strip().lower()
            key = label_map.get(raw_key)
            if key:
                normalized_value = self.normalize_derm7pt_value(key, raw_value)
                if normalized_value is not None:
                    fields[key] = normalized_value
                elif raw_value in {"white-present", "blue-only", "other"}:
                    fields[key] = None
                else:
                    fields[key] = raw_value

        if any(v is None for v in fields.values()) and ordered_values:
            normalized_values = [re.sub(r"^\d+\.\s*", "", v).strip() for v in ordered_values]
            cursor = 0
            for key in field_order:
                if fields[key] is not None:
                    continue

                assigned = None
                probe = cursor
                while probe < len(normalized_values):
                    candidate = self.normalize_derm7pt_value(key, normalized_values[probe])
                    if candidate is not None:
                        assigned = candidate
                        cursor = probe + 1
                        break
                    probe += 1

                if assigned is None and cursor < len(normalized_values):
                    candidate = self.normalize_derm7pt_value(key, normalized_values[cursor])
                    if candidate is not None:
                        assigned = candidate
                        cursor += 1

                fields[key] = assigned

        return {"fields": fields, "raw_text": text}

    def normalize_grouped_derm7pt_value(self, key: str, raw_value: str) -> Optional[str]:
        value = raw_value.strip().lower()
        value = re.sub(r"^\[\s*(.*?)\s*\]$", r"\1", value)
        value = re.sub(r"\s+", " ", value)
        value = value.replace("_", "-")

        common_aliases = {
            "none": "absent",
            "not present": "absent",
            "not seen": "absent",
            "not observed": "absent",
            "no": "absent",
            "regular present": "regular",
            "irregular present": "irregular",
            "blue only": "blue-only",
            "white only": "white-present",
            "white-present or mixed": "white-present",
            "non-dotted": "other",
            "diffuse regular": "regular",
            "localized regular": "regular",
            "diffuse irregular": "irregular",
            "localized irregular": "irregular",
            "blue areas": "blue-only",
            "white areas": "white-present",
            "combinations": "white-present",
            "arborizing": "other",
            "comma": "other",
            "hairpin": "other",
            "linear irregular": "other",
            "within regression": "other",
            "wreath": "other",
        }
        value = common_aliases.get(value, value)

        allowed_values = {
            "pigment_network": {"absent", "typical", "atypical"},
            "streaks": {"absent", "regular", "irregular"},
            "pigmentation": {"absent", "regular", "irregular"},
            "regression_structures": {"absent", "blue-only", "white-present"},
            "dots_and_globules": {"absent", "regular", "irregular"},
            "blue_whitish_veil": {"absent", "present"},
            "vascular_structures": {"absent", "dotted", "other"},
        }
        if value in allowed_values[key]:
            return value
        return None

    def backfill_grouped_derm7pt_features(self, exact: Dict[str, Any], grouped: Dict[str, Any]) -> None:
        """Fill omitted grouped Derm7pt fields from exact Derm7pt labels.

        Some compact local-model prompts ask the model to output only grouped
        fields whose label space differs from the exact label space. The
        remaining grouped fields are identity mappings and should still be
        present in parsed benchmark output.
        """
        exact_fields = exact.get("fields", {}) or {}
        grouped_fields = grouped.setdefault("fields", {})

        for key, exact_value in exact_fields.items():
            if grouped_fields.get(key) is not None or exact_value is None:
                continue
            grouped_fields[key] = self.normalize_grouped_derm7pt_value(key, str(exact_value))

    def parse_derm7pt_grouped_features(self, text: str) -> Dict[str, Any]:
        fields = {
            "pigment_network": None,
            "streaks": None,
            "pigmentation": None,
            "regression_structures": None,
            "dots_and_globules": None,
            "blue_whitish_veil": None,
            "vascular_structures": None,
        }
        label_map = {
            "pigment network": "pigment_network",
            "streaks": "streaks",
            "pigmentation": "pigmentation",
            "regression structures": "regression_structures",
            "dots and globules": "dots_and_globules",
            "blue whitish veil": "blue_whitish_veil",
            "vascular structures": "vascular_structures",
        }
        field_order = list(fields.keys())
        ordered_values = []

        xml_fields = self._extract_derm7pt_xml_pairs(text, label_map)
        for key, raw_value in xml_fields.items():
            normalized_value = self.normalize_grouped_derm7pt_value(key, raw_value)
            fields[key] = normalized_value or raw_value

        for raw_line in text.strip().splitlines():
            line = self.normalize_markdown_line(raw_line)
            if not line:
                continue
            line = re.sub(r"^\d+\.\s*", "", line)
            match = re.match(r"(.+?)\s*[:–-]\s*(.+)$", line)
            if not match:
                ordered_values.append(line.strip())
                continue
            raw_key = match.group(1).strip().lower()
            raw_value = match.group(2).strip().lower()
            key = label_map.get(raw_key)
            if key:
                normalized_value = self.normalize_grouped_derm7pt_value(key, raw_value)
                fields[key] = normalized_value or raw_value

        if any(v is None for v in fields.values()) and ordered_values:
            normalized_values = [re.sub(r"^\d+\.\s*", "", v).strip() for v in ordered_values]
            cursor = 0
            for key in field_order:
                if fields[key] is not None:
                    continue
                assigned = None
                probe = cursor
                while probe < len(normalized_values):
                    candidate = self.normalize_grouped_derm7pt_value(key, normalized_values[probe])
                    if candidate is not None:
                        assigned = candidate
                        cursor = probe + 1
                        break
                    probe += 1
                fields[key] = assigned

                if fields[key] is None and cursor < len(normalized_values):
                    candidate = self.normalize_grouped_derm7pt_value(key, normalized_values[cursor])
                    if candidate is not None:
                        fields[key] = candidate
                        cursor += 1

        return {"fields": fields, "raw_text": text}

    def parse_differential_diagnosis(self, text: str) -> Dict[str, Any]:
        """Parse differential diagnosis section."""
        diagnoses = []
        lines = text.strip().split('\n')
        
        for line in lines:
            line = self.normalize_markdown_line(line)
            if line and (line[0].isdigit() or line.startswith('-')):
                # Extract diagnosis and confidence
                confidence = self.extract_confidence_percentage(line)
                
                # Extract diagnosis name (remove numbers, confidence, etc.)
                diag_text = re.sub(r'^\d+\.?\s*', '', line)  # Remove leading numbers
                diag_text = re.sub(r'-?\s*confidence:?\s*\d+%?', '', diag_text, flags=re.IGNORECASE)
                diag_text = re.sub(r'\d+%', '', diag_text)  # Remove percentage
                diag_text = re.sub(r'\*\*', '', diag_text)
                diag_text = re.sub(r'[:-]\s*$', '', diag_text)  # Remove trailing punctuation
                diag_text = diag_text.strip()
                
                if diag_text:
                    normalized_diag = self.normalize_diagnosis_name(diag_text)
                    diagnoses.append({
                        "diagnosis": normalized_diag,
                        "confidence": confidence,
                        "raw_diagnosis": diag_text
                    })
        
        result = {"diagnoses": diagnoses}
        
        if len(diagnoses) >= 1:
            result["primary_diagnosis"] = diagnoses[0]["diagnosis"]
            result["primary_confidence"] = diagnoses[0]["confidence"]
        if len(diagnoses) >= 2:
            result["secondary_diagnosis"] = diagnoses[1]["diagnosis"]
            result["secondary_confidence"] = diagnoses[1]["confidence"]
        if len(diagnoses) >= 3:
            result["tertiary_diagnosis"] = diagnoses[2]["diagnosis"]
            result["tertiary_confidence"] = diagnoses[2]["confidence"]
            
        return result

    def _extract_visual_xml_fields(self, text: str) -> Dict[str, str]:
        label_map = {
            "image type": "image_type",
            "image quality": "image_quality",
            "artifact presence": "artifact_presence",
            "skin tone": "skin_tone",
            "hair presence": "hair_presence",
            "lesion count": "lesion_count",
            "lesion symmetry": "symmetry",
            "lesion shape": "lesion_shape",
            "lesion colors": "colors",
            "dermoscopic patterns": "patterns",
            "border characteristics": "border_characteristics",
            "vascular structures": "vascular_structures",
            "surface texture": "surface_texture",
            "seven point criteria": "seven_point_criteria",
        }
        fields: Dict[str, str] = {}
        for tag, raw_value in re.findall(r"<([A-Za-z0-9_]+)>\s*(.*?)\s*</\1>", text, flags=re.DOTALL):
            normalized_tag = tag.strip().lower().replace("_", " ")
            key = label_map.get(normalized_tag)
            if key:
                fields[key] = re.sub(r"\s+", " ", raw_value.strip())
        return fields

    def parse_visual_features_comprehensive(self, text: str) -> Dict[str, Any]:
        """Parse ALL 14 visual features fields according to prompt template."""
        fields = {
            "symmetry": None, 
            "colors": [],
            "lesion_shape": None,
            "patterns": [],
            "border_characteristics": [],
            "vascular_structures": [],
            "surface_texture": None,
            "seven_point_criteria": [],
            "image_type": None,
            "image_quality": None,
            "skin_tone": None,
            "hair_presence": None,
            "artifact_presence": [],
            "lesion_count": None
        }
        
        if not text:
            return {"fields": fields, "raw_text": text}

        xml_fields = self._extract_visual_xml_fields(text)
        if xml_fields:
            list_keys = {"artifact_presence", "colors", "patterns", "border_characteristics", "vascular_structures", "surface_texture", "seven_point_criteria"}
            for key, raw_value in xml_fields.items():
                value_text = raw_value.strip()
                if key in list_keys:
                    if value_text.lower() in {"none", "absent", "unknown", ""}:
                        fields[key] = [] if key == "seven_point_criteria" else ["none"] if key == "surface_texture" else []
                    else:
                        items = [item.strip() for item in re.split(r'[,;]', value_text) if item.strip()]
                        fields[key] = items
                else:
                    fields[key] = value_text or None
            return {"fields": fields, "raw_text": text}
            
        lines = text.strip().split('\n')
        ordered_values = []
        
        for line in lines:
            line = self.normalize_markdown_line(line)
            if not line:
                continue
                
            # Extract field number and content
            if re.match(r'^\d+\.', line):
                content = re.sub(r'^\d+\.\s*', '', line)
            else:
                content = line
            ordered_values.append(content.strip())
            
            # Parse all 12 fields according to prompt template
            
            # 1. Image Type
            if content.startswith("Image Type"):
                image_type_match = re.search(r'Image Type\s*[:–-]\s*(.+)$', content)
                if image_type_match:
                    fields["image_type"] = image_type_match.group(1).strip()
            # Fallback for old casing
            elif content.startswith("Image type"):
                image_type_match = re.search(r'Image type\s*[:–-]\s*(.+)$', content)
                if image_type_match:
                    fields["image_type"] = image_type_match.group(1).strip()

            # 2. Image Quality
            elif content.startswith("Image Quality"):
                quality_match = re.search(r'Image Quality\s*[:–-]\s*(.+)$', content)
                if quality_match:
                    fields["image_quality"] = quality_match.group(1).strip()

            # 3. Artifact Presence
            elif content.startswith("Artifact Presence"):
                artifact_match = re.search(r'Artifact Presence\s*[:–-]\s*(.+)$', content)
                if artifact_match:
                    artifact_text = artifact_match.group(1).strip()
                    if artifact_text.lower() not in ["none", "unknown"]:
                        artifact_items = [a.strip() for a in re.split(r'[,;]', artifact_text)]
                        fields["artifact_presence"] = [a for a in artifact_items if a]
            # Fallback
            elif content.startswith("Artifact presence"):
                artifact_match = re.search(r'Artifact presence\s*[:–-]\s*(.+)$', content)
                if artifact_match:
                    artifact_text = artifact_match.group(1).strip()
                    if artifact_text.lower() not in ["none", "unknown"]:
                        artifact_items = [a.strip() for a in re.split(r'[,;]', artifact_text)]
                        fields["artifact_presence"] = [a for a in artifact_items if a]

            # 4. Skin Tone
            elif content.startswith("Skin Tone"):
                skin_tone_match = re.search(r'Skin Tone\s*[:–-]\s*(.+)$', content)
                if skin_tone_match:
                    fields["skin_tone"] = skin_tone_match.group(1).strip()
            # Fallback
            elif content.startswith("Skin tone"):
                skin_tone_match = re.search(r'Skin tone\s*[:–-]\s*(.+)$', content)
                if skin_tone_match:
                    fields["skin_tone"] = skin_tone_match.group(1).strip()

            # 5. Hair Presence
            elif content.startswith("Hair Presence"):
                hair_match = re.search(r'Hair Presence\s*[:–-]\s*(.+)$', content)
                if hair_match:
                    fields["hair_presence"] = hair_match.group(1).strip()
            # Fallback
            elif content.startswith("Hair presence"):
                hair_match = re.search(r'Hair presence\s*[:–-]\s*(.+)$', content)
                if hair_match:
                    fields["hair_presence"] = hair_match.group(1).strip()

            # 6. Lesion Count
            elif content.startswith("Lesion Count"):
                count_match = re.search(r'Lesion Count\s*[:–-]\s*(.+)$', content)
                if count_match:
                    fields["lesion_count"] = count_match.group(1).strip()
            # Fallback
            elif content.startswith("Lesion count"):
                count_match = re.search(r'Lesion count\s*[:–-]\s*(.+)$', content)
                if count_match:
                    fields["lesion_count"] = count_match.group(1).strip()
            
            # 7. Lesion Symmetry (Renamed from Symmetry)
            elif content.startswith("Lesion Symmetry"):
                symmetry_match = re.search(r'Lesion Symmetry\s*[:–-]\s*(.+)$', content)
                if symmetry_match:
                    fields["symmetry"] = symmetry_match.group(1).strip()
            # Fallback for old name (optional, but safe)
            elif content.startswith("Symmetry"):
                symmetry_match = re.search(r'Symmetry\s*[:–-]\s*(.+)$', content)
                if symmetry_match:
                    fields["symmetry"] = symmetry_match.group(1).strip()
                    
            # 8. Lesion Shape
            elif content.startswith("Lesion Shape"):
                shape_match = re.search(r'Lesion Shape\s*[:–-]\s*(.+)$', content)
                if shape_match:
                    fields["lesion_shape"] = shape_match.group(1).strip()

            # 9. Lesion Colors (Renamed from Colors Present in Lesion)
            elif content.startswith("Lesion Colors"):
                colors_match = re.search(r'Lesion Colors.*?[:–-]\s*(.+)$', content)
                if colors_match:
                    colors_text = colors_match.group(1).strip()
                    if colors_text.lower() not in ["none", "unknown"]:
                        found_colors = []
                        for color in self.COLORS:
                            if color in colors_text.lower():
                                found_colors.append(color)
                        fields["colors"] = found_colors
            # Fallback for old name
            elif content.startswith("Colors Present"):
                colors_match = re.search(r'Colors Present.*?[:–-]\s*(.+)$', content)
                if colors_match:
                    colors_text = colors_match.group(1).strip()
                    if colors_text.lower() not in ["none", "unknown"]:
                        found_colors = []
                        for color in self.COLORS:
                            if color in colors_text.lower():
                                found_colors.append(color)
                        fields["colors"] = found_colors
                    
            # 10. Dermoscopic Patterns
            elif content.startswith("Dermoscopic Patterns"):
                patterns_match = re.search(r'Dermoscopic Patterns\s*[:–-]\s*(.+)$', content)
                if patterns_match:
                    patterns_text = patterns_match.group(1).strip()
                    if patterns_text.lower() not in ["none", "unknown"]:
                        patterns_list = [p.strip() for p in re.split(r'[,;]', patterns_text)]
                        fields["patterns"] = [p for p in patterns_list if p]
                        
            # 11. Border Characteristics
            elif content.startswith("Border Characteristics"):
                border_match = re.search(r'Border Characteristics\s*[:–-]\s*(.+)$', content)
                if border_match:
                    border_text = border_match.group(1).strip()
                    if border_text.lower() not in ["none", "unknown"]:
                        border_items = [b.strip() for b in re.split(r'[,;]', border_text)]
                        fields["border_characteristics"] = [b for b in border_items if b]
                        
            # 12. Vascular Structures
            elif content.startswith("Vascular Structures"):
                vascular_match = re.search(r'Vascular Structures\s*[:–-]\s*(.+)$', content)
                if vascular_match:
                    vascular_text = vascular_match.group(1).strip()
                    if vascular_text.lower() not in ["none", "unknown"]:
                        vascular_items = [v.strip() for v in re.split(r'[,;]', vascular_text)]
                        fields["vascular_structures"] = [v for v in vascular_items if v]
                        
            # 13. Surface Texture
            elif content.startswith("Surface Texture"):
                texture_match = re.search(r'Surface Texture\s*[:–-]\s*(.+)$', content)
                if texture_match:
                    texture_text = texture_match.group(1).strip()
                    if texture_text.lower() not in ["none", "unknown"]:
                        texture_items = [t.strip() for t in re.split(r'[,;]', texture_text)]
                        fields["surface_texture"] = [t for t in texture_items if t]
                    else:
                        fields["surface_texture"] = ["none"]
                    
            # 14. Seven-Point Criteria
            elif content.startswith("Seven-Point Criteria"):
                seven_point_match = re.search(r'Seven-Point Criteria\s*[:–-]\s*(.+)$', content)
                if seven_point_match:
                    criteria_text = seven_point_match.group(1).strip()
                    if criteria_text.lower() not in ["none", "unknown"]:
                        criteria_items = [c.strip() for c in re.split(r'[,;]', criteria_text)]
                        fields["seven_point_criteria"] = [c for c in criteria_items if c]

        has_labeled_values = any(
            fields[key]
            for key in [
                "image_type",
                "image_quality",
                "skin_tone",
                "hair_presence",
                "lesion_count",
                "symmetry",
                "lesion_shape",
            ]
        ) or bool(fields["colors"] or fields["patterns"] or fields["border_characteristics"] or fields["vascular_structures"] or fields["surface_texture"] or fields["seven_point_criteria"])

        if not has_labeled_values and len(ordered_values) >= 14:
            fields["image_type"] = ordered_values[0]
            fields["image_quality"] = ordered_values[1]
            artifact_text = ordered_values[2].lower()
            fields["artifact_presence"] = [] if artifact_text in {"none", "absent", "unknown"} else [a.strip() for a in re.split(r'[,;]', ordered_values[2]) if a.strip()]
            fields["skin_tone"] = ordered_values[3]
            fields["hair_presence"] = ordered_values[4]
            fields["lesion_count"] = ordered_values[5]
            fields["symmetry"] = ordered_values[6]
            fields["lesion_shape"] = ordered_values[7]
            colors_text = ordered_values[8].lower()
            fields["colors"] = [c for c in self.COLORS if c in colors_text]
            patterns_text = ordered_values[9].lower()
            fields["patterns"] = [p.strip() for p in re.split(r'[,;]', ordered_values[9]) if p.strip() and patterns_text not in {"none", "absent", "unknown"}]
            border_text = ordered_values[10].lower()
            fields["border_characteristics"] = [b.strip() for b in re.split(r'[,;]', ordered_values[10]) if b.strip() and border_text not in {"none", "absent", "unknown"}]
            vascular_text = ordered_values[11].lower()
            fields["vascular_structures"] = [v.strip() for v in re.split(r'[,;]', ordered_values[11]) if v.strip() and vascular_text not in {"none", "absent", "unknown"}]
            texture_text = ordered_values[12].lower()
            fields["surface_texture"] = ["none"] if texture_text in {"none", "absent", "unknown"} else [t.strip() for t in re.split(r'[,;]', ordered_values[12]) if t.strip()]
            criteria_text = ordered_values[13].lower()
            fields["seven_point_criteria"] = [] if criteria_text in {"none", "absent", "unknown"} else [c.strip() for c in re.split(r'[,;]', ordered_values[13]) if c.strip()]
        
        return {"fields": fields, "raw_text": text}

    def parse_vqa_responses(self, vqa_text: str) -> Dict[str, Any]:
        """Parse VQA responses section into structured format."""
        vqa_result = {
            "questions_answered": 0,
            "responses": [],
            "quality_analysis": {
                "complete_responses": 0,
                "average_answer_length": 0,
                "has_proper_xml_format": True
            },
            "raw_text": vqa_text
        }
        
        if not vqa_text:
            return vqa_result
        
        # Extract individual VQA items using regex
        vqa_pattern = r'<VQA_(\d+)>\s*<QUESTION>(.*?)</QUESTION>\s*<ANSWER>(.*?)</ANSWER>\s*</VQA_\1>'
        matches = re.findall(vqa_pattern, vqa_text, re.DOTALL)
        
        answer_lengths = []
        complete_responses = 0
        
        for match in matches:
            vqa_number, question, answer = match
            question_clean = question.strip()
            answer_clean = answer.strip()
            
            # Check if response is complete
            is_complete = len(question_clean) > 0 and len(answer_clean) > 10
            if is_complete:
                complete_responses += 1
                answer_lengths.append(len(answer_clean))
            
            vqa_item = {
                "vqa_number": int(vqa_number),
                "question": question_clean,
                "answer": answer_clean,
                "answer_length": len(answer_clean),
                "is_complete_response": is_complete
            }
            vqa_result["responses"].append(vqa_item)
        
        # Update quality metrics
        vqa_result["questions_answered"] = len(matches)
        vqa_result["quality_analysis"]["complete_responses"] = complete_responses
        if answer_lengths:
            vqa_result["quality_analysis"]["average_answer_length"] = sum(answer_lengths) / len(answer_lengths)
        
        # Check XML format quality
        if len(matches) == 0 and vqa_text.strip():
            simple_lines = [line.strip() for line in vqa_text.strip().splitlines() if line.strip()]
            for line in simple_lines:
                match = re.match(r"^\d+\.\s*(.+?)\?\s*(.+)$", line)
                if not match:
                    continue
                question_clean = match.group(1).strip() + "?"
                answer_clean = match.group(2).strip()
                is_complete = len(answer_clean) > 0
                if is_complete:
                    complete_responses += 1
                    answer_lengths.append(len(answer_clean))
                vqa_result["responses"].append({
                    "vqa_number": len(vqa_result["responses"]) + 1,
                    "question": question_clean,
                    "answer": answer_clean,
                    "answer_length": len(answer_clean),
                    "is_complete_response": is_complete,
                })

            vqa_result["questions_answered"] = len(vqa_result["responses"])
            vqa_result["quality_analysis"]["complete_responses"] = complete_responses
            if answer_lengths:
                vqa_result["quality_analysis"]["average_answer_length"] = sum(answer_lengths) / len(answer_lengths)
            vqa_result["quality_analysis"]["has_proper_xml_format"] = False

        return vqa_result

    def generate_comprehensive_analysis(self, parsed_result: Dict) -> Dict[str, Any]:
        """Generate comprehensive analysis with quality metrics."""
        analysis = {
            "quality_metrics": {
                "completeness_score": 0.0,
                "format_compliance_score": 0.0,
                "overall_quality_score": 0.0
            },
            "risk_assessment": {
                "overall_risk_level": "low",
                "melanoma_probability": "low"
            }
        }
        
        # Calculate completeness score (including VQA if present)
        total_sections = 5  # Core sections (VQA is optional)
        present_sections = sum([
            parsed_result["format_compliance"]["has_visual_features"],
            parsed_result["format_compliance"]["has_differential_diagnosis"],
            parsed_result["format_compliance"]["has_diagnostic_reasoning"],
            parsed_result["format_compliance"]["has_clinical_assessment"],
            parsed_result["format_compliance"]["has_management_recommendation"]
        ])
        
        # Add VQA analysis if present
        vqa_analysis = {}
        if parsed_result["format_compliance"]["has_vqa_responses"]:
            vqa_data = parsed_result.get("vqa_responses", {})
            vqa_analysis = {
                "questions_answered": vqa_data.get("questions_answered", 0),
                "vqa_quality_score": vqa_data.get("quality_analysis", {}).get("complete_responses", 0) / max(vqa_data.get("questions_answered", 1), 1),
                "has_vqa_responses": True
            }
        else:
            vqa_analysis = {"has_vqa_responses": False}
        analysis["quality_metrics"]["completeness_score"] = present_sections / total_sections
        analysis["vqa_analysis"] = vqa_analysis
        
        # Calculate format compliance score
        compliance_factors = sum([
            parsed_result["format_compliance"]["visual_features_compliant"],
            parsed_result["format_compliance"]["diagnosis_format_compliant"],
            parsed_result["format_compliance"]["proper_xml_format"]
        ])
        analysis["quality_metrics"]["format_compliance_score"] = compliance_factors / 3
        
        # Overall quality score
        analysis["quality_metrics"]["overall_quality_score"] = (
            analysis["quality_metrics"]["completeness_score"] * 0.6 +
            analysis["quality_metrics"]["format_compliance_score"] * 0.4
        )
        
        # Simple risk assessment
        diff_diag = parsed_result.get("differential_diagnosis", {})
        primary_diag = diff_diag.get("primary_diagnosis", "")
        
        if "melanoma" in primary_diag.lower():
            analysis["risk_assessment"]["overall_risk_level"] = "high"
            analysis["risk_assessment"]["melanoma_probability"] = "high"
        elif any("melanoma" in d.get("diagnosis", "").lower() for d in diff_diag.get("diagnoses", [])):
            analysis["risk_assessment"]["overall_risk_level"] = "moderate"
            analysis["risk_assessment"]["melanoma_probability"] = "moderate"
        
        return analysis

    def process_jsonl_file(self, file_path: str) -> Tuple[List[Dict], Dict]:
        """Process JSONL file and return parsing results with data inheritance."""
        results = []
        stats = {
            "total_responses": 0,
            "successful_parses": 0,
            "format_compliance": {"has_all_sections": 0},
            "parsing_errors": []
        }
        
        with open(file_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue
                    
                try:
                    # Load original data
                    original_data = json.loads(line.strip())
                    stats["total_responses"] += 1
                    
                    # Extract response content (support both old and new formats)
                    if "output_data" in original_data:
                        # New format
                        response_content = original_data.get("output_data", {}).get("response_content", "")
                    else:
                        # Legacy format
                        response_content = original_data.get("legacy_output", {}).get("response_content", "")
                    
                    # Parsing
                    parsed_result = self.parse_response(response_content)
                    
                    # Data inheritance - preserve ALL original information
                    result_with_inheritance = {
                        **original_data,  # All original data
                        "parsed_content": parsed_result  # Add parsing results
                    }
                    
                    if parsed_result["parsing_success"]:
                        stats["successful_parses"] += 1
                        
                    if all(parsed_result["format_compliance"][key] for key in [
                        "has_visual_features", "has_differential_diagnosis", 
                        "has_diagnostic_reasoning", "has_clinical_assessment",
                        "has_management_recommendation"
                    ]):
                        stats["format_compliance"]["has_all_sections"] += 1
                    
                    results.append(result_with_inheritance)
                    
                except json.JSONDecodeError as e:
                    stats["parsing_errors"].append(f"Line {line_num}: JSON decode error - {e}")
                except Exception as e:
                    stats["parsing_errors"].append(f"Line {line_num}: Parsing error - {e}")
        
        return results, stats

    def generate_summary_report(self, results: List[Dict], stats: Dict, output_path: str = None) -> Dict[str, Any]:
        """Generate comprehensive summary report."""
        if not results:
            return {"error": "No results to analyze"}
        
        report = {
            "experiment_summary": {
                "total_samples": len(results),
                "successful_parses": stats["successful_parses"],
                "success_rate": stats["successful_parses"] / len(results) if results else 0
            },
            "format_compliance": {
                "all_sections_present": stats["format_compliance"]["has_all_sections"],
                "compliance_rate": stats["format_compliance"]["has_all_sections"] / len(results) if results else 0
            },
            "diagnosis_distribution": {},
            "recommendation_distribution": {},
            "vqa_analysis": {
                "responses_with_vqa": 0,
                "average_questions_answered": 0,
                "vqa_quality_metrics": {}
            },
            "quality_metrics": {"average_scores": {}},
            "data_inheritance_verification": {
                "original_fields_preserved": True,
                "enhanced_fields_added": True,
                "sample_verification": {}
            }
        }
        
        # Analyze diagnoses, recommendations, and VQA
        primary_diagnoses = []
        recommendations = []
        quality_scores = []
        vqa_stats = {
            "total_with_vqa": 0,
            "total_questions_answered": 0,
            "quality_scores": []
        }
        
        # Verify data inheritance in first sample
        if results:
            sample = results[0]
            # Check for either old or new keys
            has_legacy = all(field in sample for field in ["sample_info", "legacy_input", "legacy_output"])
            has_new = all(field in sample for field in ["sample_info", "input_data", "output_data"])
            
            report["data_inheritance_verification"]["sample_verification"] = {
                "has_legacy_fields": has_legacy,
                "has_new_fields": has_new
            }
            report["data_inheritance_verification"]["parsing_added"] = "parsed_content" in sample
        
        for result in results:
            parsed_data = result.get("parsed_content", {})
            
            # Primary diagnosis
            diff_diag = parsed_data.get("differential_diagnosis", {})
            if diff_diag.get("primary_diagnosis"):
                primary_diagnoses.append(diff_diag["primary_diagnosis"])
            
            # Management recommendation
            mgmt_rec = parsed_data.get("management_recommendation", {})
            if mgmt_rec.get("recommendation"):
                recommendations.append(mgmt_rec["recommendation"])
            
            # Quality metrics
            comp_analysis = parsed_data.get("comprehensive_analysis", {})
            quality_metrics = comp_analysis.get("quality_metrics", {})
            if quality_metrics.get("overall_quality_score"):
                quality_scores.append(quality_metrics["overall_quality_score"])
            
            # VQA analysis
            vqa_data = parsed_data.get("vqa_responses", {})
            if vqa_data and vqa_data.get("questions_answered", 0) > 0:
                vqa_stats["total_with_vqa"] += 1
                vqa_stats["total_questions_answered"] += vqa_data.get("questions_answered", 0)
                vqa_quality = vqa_data.get("quality_analysis", {})
                if vqa_quality.get("complete_responses", 0) > 0:
                    vqa_quality_score = vqa_quality["complete_responses"] / vqa_data.get("questions_answered", 1)
                    vqa_stats["quality_scores"].append(vqa_quality_score)
        
        # Distribution analysis
        from collections import Counter
        report["diagnosis_distribution"] = dict(Counter(primary_diagnoses))
        report["recommendation_distribution"] = dict(Counter(recommendations))
        
        # VQA analysis summary
        report["vqa_analysis"]["responses_with_vqa"] = vqa_stats["total_with_vqa"]
        if vqa_stats["total_with_vqa"] > 0:
            report["vqa_analysis"]["average_questions_answered"] = vqa_stats["total_questions_answered"] / vqa_stats["total_with_vqa"]
            if vqa_stats["quality_scores"]:
                report["vqa_analysis"]["vqa_quality_metrics"] = {
                    "average_quality_score": sum(vqa_stats["quality_scores"]) / len(vqa_stats["quality_scores"]),
                    "samples_with_quality_data": len(vqa_stats["quality_scores"])
                }
        
        if quality_scores:
            report["quality_metrics"]["average_scores"] = {
                "overall_quality": sum(quality_scores) / len(quality_scores),
                "sample_count": len(quality_scores)
            }
        
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
        
        return report


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(description="Response Parser")
    parser.add_argument("--experiment_dir", required=True, help="Path to experiment directory")
    parser.add_argument("--output_subdir", default="parsing_results", help="Output subdirectory name")
    
    args = parser.parse_args()
    
    # Initialize parser
    response_parser = ResponseParser()
    
    experiment_path = Path(args.experiment_dir)
    if not experiment_path.exists():
        print(f"Error: Experiment directory not found: {args.experiment_dir}")
        return 1
    
    # Read experiment summary to get model list
    experiment_summary_path = experiment_path / "experiment_summary.json"
    if not experiment_summary_path.exists():
        print(f"Error: Experiment summary not found: {experiment_summary_path}")
        return 1
    
    with open(experiment_summary_path, 'r') as f:
        experiment_summary = json.load(f)
    
    # Create output directory
    output_dir = experiment_path / args.output_subdir
    output_dir.mkdir(exist_ok=True)
    
    # Process each model
    all_model_results = {}
    processing_summary = {
        "experiment_name": experiment_summary.get("experiment_name"),
        "processing_timestamp": datetime.now().isoformat(),
        "successful_models": [],
        "failed_models": [],
        "total_responses_processed": 0
    }
    
    for model_result in experiment_summary.get("results", []):
        model_name = model_result["model_name"]
        model_dir = Path(model_result["results_dir"])
        
        # Find the results.jsonl file
        results_file = model_dir / "results.jsonl"
        if not results_file.exists():
            print(f"Warning: No results.jsonl found for {model_name}")
            processing_summary["failed_models"].append({"model": model_name, "reason": "No results file"})
            continue
        
        print(f"Processing parsing for {model_name}...")
        
        try:
            # Process the model's results
            results, stats = response_parser.process_jsonl_file(str(results_file))
            
            # Create model-specific output directory
            model_output_dir = output_dir / model_name
            model_output_dir.mkdir(exist_ok=True)
            
            # Save parsed results
            output_file = model_output_dir / "parsed_results.json"
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)
            
            # Generate and save summary report
            report_file = model_output_dir / "parsing_summary.json"
            report = response_parser.generate_summary_report(results, stats, str(report_file))
            
            all_model_results[model_name] = {
                "results": results,
                "stats": stats,
                "report": report,
                "output_file": str(output_file)
            }
            
            processing_summary["successful_models"].append(model_name)
            processing_summary["total_responses_processed"] += stats["total_responses"]
            
            print(f"  Success: {stats['successful_parses']}/{stats['total_responses']} responses parsed")
            
        except Exception as e:
            print(f"  Error processing {model_name}: {e}")
            processing_summary["failed_models"].append({"model": model_name, "reason": str(e)})
    
    # Save processing index
    index_file = output_dir / "parsing_index.json"
    with open(index_file, 'w') as f:
        json.dump(processing_summary, f, indent=2)
    
    # Generate cross-model comparison if multiple models
    if len(all_model_results) > 1:
        comparison_file = output_dir / "cross_model_comparison.json"
        comparison_data = generate_cross_model_comparison(all_model_results)
        with open(comparison_file, 'w') as f:
            json.dump(comparison_data, f, indent=2)
        print(f"Cross-model comparison saved to: {comparison_file}")
    
    print(f"\nParsing complete!")
    print(f"Processed {len(processing_summary['successful_models'])} models")
    print(f"Total responses: {processing_summary['total_responses_processed']}")
    print(f"Results saved to: {output_dir}")
    
    return 0


def generate_cross_model_comparison(all_model_results: Dict) -> Dict:
    """Generate comparison analysis across models."""
    comparison = {
        "summary": {
            "models_compared": list(all_model_results.keys()),
            "comparison_timestamp": datetime.now().isoformat()
        },
        "diagnosis_agreement": {},
        "quality_metrics_comparison": {},
        "format_compliance_comparison": {}
    }
    
    # Compare diagnosis distributions
    for model_name, model_data in all_model_results.items():
        report = model_data["report"]
        comparison["diagnosis_agreement"][model_name] = report.get("diagnosis_distribution", {})
        comparison["quality_metrics_comparison"][model_name] = report.get("quality_metrics", {})
        comparison["format_compliance_comparison"][model_name] = report.get("format_compliance", {})
    
    return comparison


if __name__ == "__main__":
    main()
