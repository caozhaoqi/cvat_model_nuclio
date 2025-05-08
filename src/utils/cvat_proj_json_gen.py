# -*- coding: utf-8 -*-
"""
Time:     2025/5/7 17:40 - Refined layered text document parser for CVAT JSON generation
Author:   ZhaoQi Cao(czq)
Version:  V 1.3.3 (Adapting to example JSON structure, single label focus)
File:     cvat_proj_json_gen.py
date:     2025/5/8.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
import json
import os
import re


# --- START OF parse_layered_attributes_from_text function (largely unchanged from V 1.3.2) ---
def parse_layered_attributes_from_text(doc_text):
    """
    Parses layered attribute definitions from a text document line by line,
    supporting the new '-' prefix for sub-categories and options.
    Includes refined default value handling.
    """
    attributes = []
    current_attribute = None
    attr_def_regex = re.compile(r'^\s*(\d+)\.\s*([^ (:]+)\s*.*?:\s*$')
    attr_type_regex = re.compile(r'^\s*[a-z]\.\s*Type:\s*([^,]+?),\s*Mutable:\s*([^.]+)\.$')
    default_value_regex = re.compile(r'^\s*Default Value:\s*(.*)\s*$')

    sub_category_regex = re.compile(r'^\s*-\s*([^ (:]+)\s*\(.*?\):\s*.*$')
    option_regex = re.compile(r'^\s*-\s*([^ (]+)\s*.*$')

    lines = doc_text.split('\n')

    for line in lines:
        line = line.rstrip()

        attr_match = attr_def_regex.match(line)
        if attr_match:
            if current_attribute is not None:
                attributes.append(current_attribute)
            attr_name = attr_match.group(2).strip()
            current_attribute = {
                "name": attr_name,
                "values": [],
            }

        elif current_attribute is not None and "input_type" not in current_attribute:
            type_match = attr_type_regex.match(line)
            if type_match:
                input_type = type_match.group(1).strip().lower()
                mutable_str = type_match.group(2).strip().lower()
                if input_type in ["select", "radio", "checkbox", "text", "number", "date"]:
                    current_attribute["input_type"] = input_type
                else:
                    current_attribute["input_type"] = "text"
                current_attribute["mutable"] = (mutable_str == "true")

        elif current_attribute is not None and "input_type" in current_attribute:
            default_val_match = default_value_regex.match(line)
            sub_cat_match = sub_category_regex.match(line)
            option_match = option_regex.match(line)

            if default_val_match:
                current_attribute["default_value"] = default_val_match.group(1).strip()
            elif sub_cat_match:
                pass
            elif option_match:
                if current_attribute.get("input_type") in ["select", "radio"]:
                    option_value = option_match.group(1).strip()
                    current_attribute["values"].append(option_value)

    if current_attribute is not None:
        attributes.append(current_attribute)

    final_attributes = []
    for attr_dict in attributes:
        if "name" not in attr_dict or "input_type" not in attr_dict:
            continue
        if "mutable" not in attr_dict:
            attr_dict["mutable"] = True

        is_select_or_radio = attr_dict["input_type"] in ["select", "radio"]

        if not is_select_or_radio:
            attr_dict["values"] = []
        else:
            if "values" not in attr_dict or not isinstance(attr_dict.get("values"), list):
                attr_dict["values"] = []

        # Refined Default Value Handling
        parsed_default_value = attr_dict.get("default_value")
        attr_values = attr_dict.get("values", [])

        if attr_dict["input_type"] == "checkbox":
            # Standard CVAT practice: values list is empty for checkbox.
            # If your example JSON's values: ["false"] for checkbox is a strict requirement,
            # this part needs to be changed to: attr_dict["values"] = ["false"]
            attr_dict["values"] = []  # Standard practice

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
                else:
                    attr_dict["default_value"] = attr_values[0]
            else:
                attr_dict["default_value"] = ""

        elif attr_dict["input_type"] in ["number", "date"]:
            attr_dict["default_value"] = str(
                parsed_default_value) if parsed_default_value is not None and parsed_default_value != "N/A" else ""

        if "default_value" not in attr_dict:  # Final fallback
            attr_dict["default_value"] = ""

        final_attributes.append(attr_dict)
    return final_attributes


# --- END OF parse_layered_attributes_from_text function ---


def generate_cvat_json_from_file(input_filepath,
                                 label_name="person",
                                 label_color="#c06060",  # Using color from your example for "person"
                                 label_type="any",  # Using type from your example
                                 target_attribute_names=None,  # If None, use all parsed attributes
                                 output_json_filepath=None):
    """
    Reads attribute definitions from a text file, parses them,
    and generates the CVAT JSON structure for a single label.
    Omits 'id' fields.
    """
    doc_text = ""
    try:
        with open(input_filepath, 'r', encoding='utf-8') as f:
            doc_text = f.read()
    except FileNotFoundError:
        print(f"Error: Input document not found at '{input_filepath}'")
        return None
    except Exception as e:
        print(f"Error reading input document '{input_filepath}': {e}")
        return None

    all_parsed_attributes = parse_layered_attributes_from_text(doc_text)

    if not all_parsed_attributes:
        print("No valid attribute definitions found in the document.")
        # Return a structure with an empty attributes list if no attributes parsed
        # This might still be a valid (though empty) label for CVAT
        attributes_for_json = []
    elif target_attribute_names:  # If specific attribute names are targeted
        parsed_attributes_dict = {attr['name']: attr for attr in all_parsed_attributes}
        attributes_for_json = []
        for name in target_attribute_names:
            if name in parsed_attributes_dict:
                attributes_for_json.append(parsed_attributes_dict[name])
            else:
                print(f"Warning: Target attribute '{name}' was specified but not found. It will be omitted.")
    else:  # Use all parsed attributes
        attributes_for_json = all_parsed_attributes

    # Construct the CVAT JSON structure for a single label
    # Note: 'id' fields are omitted as they should be assigned by CVAT on import for new labels.
    cvat_label_definition = {
        "name": label_name,
        "color": label_color,
        "type": label_type,
        "attributes": attributes_for_json
    }

    # The final JSON should be a list containing this label definition
    cvat_labels_structure = [cvat_label_definition]

    json_string = json.dumps(cvat_labels_structure, indent=2, ensure_ascii=False)  # Using indent 2 from your example

    if output_json_filepath:
        try:
            output_dir = os.path.dirname(output_json_filepath)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)
            with open(output_json_filepath, 'w', encoding='utf-8') as f_out:
                f_out.write(json_string)
            print(f"CVAT attributes JSON successfully generated to: {output_json_filepath}")
        except Exception as e:
            print(f"Error writing JSON file '{output_json_filepath}': {e}")
    return json_string


if __name__ == "__main__":
    input_txt_file = "/Users/zg/Desktop/动作标签标注-0508.txt"  # Path to your text file
    output_json_file = "./cvat_json/person_label_definition_0508.json"

    # If you want to filter which attributes from the .txt file are included:
    # Define the list of attribute names you want.
    # If target_attribute_names is None or an empty list, all parsed attributes will be included.
    # target_attribute_names = [
    #     "quality", "age_group", "facial_action", "gender", "action", "pose",
    #     "truncated", "occluded"
    # ]
    # For this run, let's try to include ALL attributes parsed from your txt file
    # assuming your txt file only contains attributes for the "person" label.
    target_attribute_names = None  # Set to None to include all parsed attributes

    if not os.path.exists(input_txt_file):
        print(f"Input file '{input_txt_file}' not found. Please create it or check the path.")
    else:
        print(f"Processing file: {input_txt_file} for label 'person'")
        # Using "person" specific color and type from your example.
        # If your .txt defines attributes for a different primary label, change "person", color, and type here.
        generated_json = generate_cvat_json_from_file(
            input_filepath=input_txt_file,
            label_name="person",
            label_color="#c06060",  # From your example for "person"
            label_type="any",  # From your example
            target_attribute_names=target_attribute_names,
            output_json_filepath=output_json_file
        )
        if generated_json:
            print("\n--- Generated CVAT Label JSON (Single Label - 'person') ---")
            # print(generated_json) # Can be very long
            print(f"JSON output saved to {output_json_file}")
            print("---------------------------------------------------------")
            print("This JSON is for a NEW label definition. 'id' fields are omitted.")
            print("Verify 'default_value' and 'values' for all attributes, especially 'select' and 'checkbox'.")