# -*- coding: utf-8 -*-
"""
Time:     2025/5/7 17:40 - Refined layered text document parser for CVAT XML generation
Author:   ZhaoQi Cao(czq)
Version:  V 1.4.3 (Added Debugging for Parsing Issues)
File:     cvat_proj_xml_gen_from_file.py
date:     2025/5/8.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
import os
import re
import xml.etree.ElementTree as ET
from xml.dom import minidom
from copy import deepcopy

# --- START OF DEBUGGING MULTI-LABEL PARSER function ---
def parse_attributes_from_multi_label_text(doc_text):
    """
    Parses layered attribute definitions for multiple labels from a text document.
    Handles mixed definition formats and Left/Right splitting. Includes debugging prints.

    Returns:
        A dictionary where keys are label names (lowercase) and values are lists of
        attribute dictionaries for that label.
    """
    print("--- Starting Parser ---") # DEBUG
    parsed_labels = {}
    current_label_name = None
    current_attributes_list = []
    current_attribute = None

    # Regex for label start: Try making it slightly more flexible with spacing.
    label_start_regex = re.compile(r"^\s*\(\s*\d+\s*\)\s*.*?\(\s*([a-zA-Z_]+)\s*\).*\:\s*$")

    # Regex for attribute lines: Match potential numbering/lettering, then the name part.
    attr_def_regex = re.compile(r"^\s*([\w\.\-]+)\.?\s*([^(: M]+)")

    # Inline detail regexes (Case-insensitive)
    type_regex_inline = re.compile(r'(?i)\b(select|radio|checkbox|text)\b')
    mutable_regex_inline = re.compile(r'(?i)Mutable:\s*(True|False)')
    default_regex_inline = re.compile(r'(?i)Default(?: Value)?:\s*(.*?)($|,\s*Values:|, Mutable:|\.)')
    values_regex_inline = re.compile(r'(?i)Values:\s*(.*)$')

    # Subsequent line detail regexes
    attr_type_regex_nextline = re.compile(r'^\s*[a-z]\.\s*Type:\s*([^,]+?),\s*Mutable:\s*([^.]+)\.$')
    default_value_regex_nextline = re.compile(r'^\s*Default Value:\s*(.*)\s*$')
    option_regex = re.compile(r'^\s*-\s*([^ (]+)\s*.*$')
    values_introducer_regex = re.compile(r'^\s*[a-z]?\.?\s*Values:\s*$')
    sub_category_regex = re.compile(r'^\s*-\s*([^ (:]+)\s*\(.*?\):\s*.*$')

    lines = doc_text.split('\n')
    is_defining_attribute = False
    values_were_inline_flag = False

    print(f"Processing {len(lines)} lines.") # DEBUG

    for line_num, line in enumerate(lines):
        original_line = line
        line = line.strip()
        # print(f"L{line_num+1}: Raw='{original_line[:60]}...' Stripped='{line[:60]}...'") # DEBUG (Limit print length)

        if not line or line.startswith("标注思路") or line.startswith("动作标签标注"):
            continue

        label_match = label_start_regex.match(original_line) # Match on original line for potential leading space sensitivity
        attr_match = attr_def_regex.match(line)

        # --- Check for Label Start ---
        if label_match:
            print(f"L{line_num+1}: **Label Start Matched**") # DEBUG
            if current_label_name and current_attribute:
                 if "/" not in current_attribute.get("_original_name", ""):
                     current_attributes_list.append(current_attribute)
            if current_label_name:
                print(f"--- Finalizing Label: {current_label_name} with {len(current_attributes_list)} attributes ---") # DEBUG
                parsed_labels[current_label_name] = post_process_attributes(current_attributes_list)

            current_label_name = label_match.group(1).strip().lower()
            current_attributes_list = []
            current_attribute = None
            is_defining_attribute = False
            print(f"--- Started New Label: {current_label_name} ---") # DEBUG
            continue

        if not current_label_name: # Skip until a label context is established
            # print(f"L{line_num+1}: Skipping line, no current label.") # DEBUG (can be verbose)
            continue

        # --- Check for Attribute Start ---
        is_potential_attr_start = False
        if attr_match:
             num_part = attr_match.group(1)
             name_part = attr_match.group(2).strip()
             # More robust check to distinguish attr lines from type/value lines etc.
             is_detail_line = re.match(r"^\s*[a-z]\.\s*(Type|Values|Mutable|Default)", original_line, re.IGNORECASE)
             if (any(c.isdigit() for c in num_part) or '.' in num_part or (len(num_part) == 1 and num_part.isalpha())) and \
                len(name_part) > 1 and ':' in original_line and not is_detail_line:
                 is_potential_attr_start = True
                 # print(f"L{line_num+1}: Potential Attribute Start: Num='{num_part}', Name='{name_part}'") # DEBUG

        if is_potential_attr_start:
            # print(f"L{line_num+1}: **Attribute Start Confirmed**") # DEBUG
            if current_attribute: # Finalize previous attribute for the current label
                if "/" not in current_attribute.get("_original_name", ""):
                    current_attributes_list.append(current_attribute)
                    # print(f"    Added previous attribute: {current_attribute['name']}") # DEBUG
            current_attribute = None

            base_name = attr_match.group(2).strip()
            original_name_for_split_check = base_name

            split_names = []
            if "/" in base_name:
                parts = [p.strip() for p in base_name.split('/')]
                if len(parts) == 2:
                    split_names = parts
                    base_name = parts[0]
                else:
                    base_name = parts[0] if parts else base_name

            current_attribute = {
                "name": base_name,
                "_original_name": original_name_for_split_check,
                "values": [], "input_type": "text", "mutable": True, "default_value": "",
            }
            is_defining_attribute = True
            values_were_inline_flag = False
            # print(f"  --- Started New Attribute: {current_attribute['name']} ---") # DEBUG

            # --- Parse inline details ---
            type_match_inline = type_regex_inline.search(original_line)
            mutable_match_inline = mutable_regex_inline.search(original_line)
            default_match_inline = default_regex_inline.search(original_line)
            values_match_inline = values_regex_inline.search(original_line) # Track if values defined inline

            if type_match_inline:
                type_str = type_match_inline.group(1).lower()
                if "radio or select" in original_line.lower() or "select or radio" in original_line.lower(): current_attribute["input_type"] = "select"
                elif type_str in ["select", "radio", "checkbox", "text"]: current_attribute["input_type"] = type_str
                # print(f"    Inline Type: {current_attribute['input_type']}")

            if mutable_match_inline:
                current_attribute["mutable"] = (mutable_match_inline.group(1).lower() == "true")
                # print(f"    Inline Mutable: {current_attribute['mutable']}")

            if default_match_inline:
                default_val_str = default_match_inline.group(1).strip()
                if default_val_str.endswith(',') or default_val_str.endswith('.'): default_val_str = default_val_str[:-1].strip()
                if " Values:" in default_val_str: default_val_str = default_val_str.split(" Values:")[0].strip()
                if " Mutable:" in default_val_str: default_val_str = default_val_str.split(" Mutable:")[0].strip()
                current_attribute["default_value"] = default_val_str
                # print(f"    Inline Default: '{current_attribute['default_value']}'")

            if values_match_inline:
                 values_were_inline_flag = True
                 values_str = values_match_inline.group(1).strip()
                 current_attribute["values"] = [v.strip() for v in values_str.split(',') if v.strip()]
                 # print(f"    Inline Values: {current_attribute['values']}")

            # --- Handle Left/Right split immediately ---
            if split_names:
                # print(f"    Handling split attribute: {split_names}") # DEBUG
                current_attributes_list.append(current_attribute) # Add Left
                # print(f"      Added Left: {current_attribute['name']}") # DEBUG
                second_attribute = deepcopy(current_attribute)
                second_attribute["name"] = split_names[1] # Set Right name
                current_attributes_list.append(second_attribute) # Add Right
                # print(f"      Added Right: {second_attribute['name']}") # DEBUG
                current_attribute = None # Handled this pair
                is_defining_attribute = False

            continue # Processed attr start line

        # --- Process subsequent lines if defining an attribute ---
        if is_defining_attribute and current_attribute:
            type_match_next = attr_type_regex_nextline.match(line)
            default_match_next = default_value_regex_nextline.match(line)
            values_intro_match = values_introducer_regex.match(line)
            sub_cat_match = sub_category_regex.match(line)
            option_match = option_regex.match(line)

            # Only parse type/default from next line if not already set well from inline parse
            if type_match_next and current_attribute.get("input_type") == "text": # Check if type wasn't already set better inline
                input_type = type_match_next.group(1).strip().lower()
                mutable_str = type_match_next.group(2).strip().lower()
                if input_type in ["select", "radio", "checkbox", "text", "number", "date"]:
                    current_attribute["input_type"] = input_type
                current_attribute["mutable"] = (mutable_str.lower() == "true")
                # print(f"    Nextline Type: {current_attribute['input_type']}, Mutable: {current_attribute['mutable']}")

            elif default_match_next and not current_attribute.get("default_value"): # Check if default wasn't already set inline
                 current_attribute["default_value"] = default_match_next.group(1).strip()
                 # print(f"    Nextline Default: '{current_attribute['default_value']}'")

            elif values_intro_match: pass
            elif sub_cat_match: pass

            elif option_match:
                 # Add option only if type is select/radio AND values were NOT defined inline
                 if current_attribute.get("input_type") in ["select", "radio"] and not values_were_inline_flag:
                     option_value = option_match.group(1).strip()
                     if not (option_value.endswith(':') and '(' in option_value and ')' in option_value):
                        current_attribute["values"].append(option_value)
                        # print(f"    Multi-line Option: {option_value}")


    # --- Finalize the last label and its last attribute ---
    if current_label_name and current_attribute:
         if "/" not in current_attribute.get("_original_name", ""): # Avoid adding base if split handled
            current_attributes_list.append(current_attribute)
            # print(f"--- Added final attribute {current_attribute['name']} to {current_label_name} ---") # DEBUG
    if current_label_name:
        print(f"--- Finalizing Last Label: {current_label_name} with {len(current_attributes_list)} attributes ---") # DEBUG
        parsed_labels[current_label_name] = post_process_attributes(current_attributes_list)

    print(f"--- Parser Finished. Found labels: {list(parsed_labels.keys())} ---") # DEBUG
    return parsed_labels
# --- END OF DEBUGGING MULTI-LABEL PARSER function ---


# --- post_process_attributes function (No changes needed from V1.4.2) ---
def post_process_attributes(attributes_list):
    """Applies validation and default value logic to a list of attributes."""
    final_attributes = []
    for attr_dict in attributes_list:
        if "name" not in attr_dict or not attr_dict.get("name") or "input_type" not in attr_dict:
            continue
        if "mutable" not in attr_dict:
            attr_dict["mutable"] = True # Default mutable to True

        is_select_or_radio = attr_dict["input_type"] in ["select", "radio"]

        if not is_select_or_radio:
            attr_dict["values"] = []
        else:
            if "values" not in attr_dict or not isinstance(attr_dict.get("values"), list):
                attr_dict["values"] = []

        parsed_default_value = attr_dict.get("default_value")
        attr_values = attr_dict.get("values", [])

        if attr_dict["input_type"] == "checkbox":
            attr_dict["values"] = []
            if isinstance(parsed_default_value, bool):
                 attr_dict["default_value"] = "true" if parsed_default_value else "false"
            elif isinstance(parsed_default_value, str) and parsed_default_value.lower() in ["true", "false"]:
                 attr_dict["default_value"] = parsed_default_value.lower()
            else:
                 attr_dict["default_value"] = "false"

        elif attr_dict["input_type"] == "text":
            attr_dict["default_value"] = str(parsed_default_value) if parsed_default_value is not None else ""

        elif is_select_or_radio:
            if attr_values:
                if parsed_default_value is not None and parsed_default_value in attr_values:
                    attr_dict["default_value"] = parsed_default_value
                elif parsed_default_value == "" or parsed_default_value == "N/A" or parsed_default_value is None:
                    attr_dict["default_value"] = attr_values[0]
                elif parsed_default_value is not None and parsed_default_value not in attr_values:
                     attr_dict["default_value"] = attr_values[0]
                else:
                    attr_dict["default_value"] = attr_values[0]
            else: # No options defined
                attr_dict["default_value"] = ""

        elif attr_dict["input_type"] in ["number", "date"]:
            attr_dict["default_value"] = str(parsed_default_value) if parsed_default_value is not None and parsed_default_value != "N/A" else ""

        if "default_value" not in attr_dict: # Final fallback
            attr_dict["default_value"] = ""

        if "_original_name" in attr_dict: # Clean up helper field
            del attr_dict["_original_name"]

        final_attributes.append(attr_dict)
    return final_attributes
# --- END OF post_process_attributes function ---


# --- XML Generation function (No changes needed from V1.4.2) ---
def generate_cvat_xml_labels(parsed_labels_dict,
                             default_color="#808080",
                             default_type="any",
                             output_xml_filepath=None):
    """
    Generates the <labels> section of CVAT XML from parsed label data.
    Omits 'id' fields. Uses specific colors for person/animal/vehicle if found.
    """
    root_labels_element = ET.Element("labels")

    for label_name, attributes_list in parsed_labels_dict.items():
        label_element = ET.SubElement(root_labels_element, "label")

        ET.SubElement(label_element, "name").text = label_name

        color_element = ET.SubElement(label_element, "color")
        if label_name == "person": color_element.text = "#c06060"
        elif label_name == "animal": color_element.text = "#c00000"
        elif label_name == "vehicle": color_element.text = "#4040c0"
        else: color_element.text = default_color

        ET.SubElement(label_element, "type").text = default_type

        attributes_element = ET.SubElement(label_element, "attributes")

        for attr_dict in attributes_list:
            attribute_element = ET.SubElement(attributes_element, "attribute")

            ET.SubElement(attribute_element, "name").text = attr_dict.get("name", "unknown_attribute")
            ET.SubElement(attribute_element, "mutable").text = "True" if attr_dict.get("mutable", True) else "False"
            ET.SubElement(attribute_element, "input_type").text = attr_dict.get("input_type", "text")
            ET.SubElement(attribute_element, "default_value").text = attr_dict.get("default_value", "")

            values_element = ET.SubElement(attribute_element, "values")
            input_type = attr_dict.get("input_type")
            attr_values = attr_dict.get("values", [])

            if input_type == "checkbox":
                values_element.text = "false" # Match example XML
            elif input_type == "text":
                values_element.text = ""
            elif input_type in ["select", "radio"]:
                values_element.text = "\n".join(attr_values)
            else:
                values_element.text = ""

    rough_string = ET.tostring(root_labels_element, 'utf-8')
    reparsed = minidom.parseString(rough_string)
    pretty_xml_string = reparsed.toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")

    # Remove <?xml...> declaration for clean <labels> block output
    labels_start_index = pretty_xml_string.find("<labels>")
    final_xml_output = pretty_xml_string[labels_start_index:] if labels_start_index != -1 else pretty_xml_string

    if output_xml_filepath:
        try:
            output_dir = os.path.dirname(output_xml_filepath)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)
            with open(output_xml_filepath, 'w', encoding='utf-8') as f_out:
                f_out.write(final_xml_output)
            print(f"CVAT labels XML successfully generated to: {output_xml_filepath}")
        except Exception as e:
            print(f"Error writing XML file '{output_xml_filepath}': {e}")

    return final_xml_output
# --- END OF generate_cvat_xml_labels function ---


# --- Main execution block ---
if __name__ == "__main__":
    input_txt_file = "/Users/zg/Desktop/动作标签标注-0508.txt" # Use the actual path provided by user
    output_xml_file = "./cvat_xml/generated_labels_full_debug.xml" # Changed output name

    if not os.path.exists(input_txt_file):
        print(f"Input file '{input_txt_file}' not found. Please create it or check the path.")
    else:
        print(f"Processing file: {input_txt_file} to generate CVAT XML labels")
        try:
            with open(input_txt_file, 'r', encoding='utf-8') as f:
                doc_text = f.read()

            # Parse all labels and their attributes from the text
            parsed_labels_data = parse_attributes_from_multi_label_text(doc_text)

            if not parsed_labels_data:
                 print("--------------------------------------------")
                 print("ERROR: No labels or attributes found in the document.")
                 print("Check parser logic and TXT file format.")
                 print("--------------------------------------------")
            else:
                print(f"Successfully parsed labels: {list(parsed_labels_data.keys())}")

                # Generate the XML <labels> block for all parsed labels
                generated_xml = generate_cvat_xml_labels(
                    parsed_labels_dict=parsed_labels_data,
                    output_xml_filepath=output_xml_file
                )
                if generated_xml:
                    print("\n--- Generated CVAT Labels XML (Sample Start) ---")
                    print('\n'.join(generated_xml.split('\n')[:30])) # Preview first 30 lines
                    print("...")
                    print("--- Full XML output saved to file ---")
                    print("\nCRITICAL REMINDER:")
                    print("The generated XML reflects the *current* state of your TXT file.")
                    print("You MUST split attributes with very long option lists (like Body_Action,")
                    print("Vehicle_Type, etc.) in your TXT file using a")
                    print("chosen strategy (e.g., category splitting) BEFORE generating the")
                    print("final XML that you intend to import into CVAT to avoid the")
                    print("'DataError: value too long' database error.")

        except Exception as e:
            print(f"An error occurred during processing: {e}")
            import traceback
            traceback.print_exc()