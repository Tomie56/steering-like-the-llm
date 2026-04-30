# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

from ase.visualization import token_activations_to_html


def create_token_visualizations(intermediate_results, positive_examples: list[str], negative_examples: list[str], tokenizer, layer, output_html_file=None):
    def _create_html_for_example(i, positive: bool):
        if positive:
            if i >= len(positive_examples):
                return ""
            idx, input_text = positive_examples[i]
        else:
            if i >= len(negative_examples):
                return ""
            idx, input_text = negative_examples[i]
        html_example = f"<h3>{'Positive' if positive else 'Negative'} Example</h3>"

        tokens = tokenizer.tokenize(input_text)
        if hasattr(intermediate_results[idx][layer], "location_fits"):
            location_fits = intermediate_results[idx][layer].location_fits[0, :]
            html_example += "<h4>Location Fits</h4>"
            html_example += token_activations_to_html(tokens, location_fits, max(max(location_fits), 1e-6))
            
        steering_coeffs = intermediate_results[idx][layer].steering_coefficients[0, :]
        html_example += "<h4>Steering Coefficients</h4>"
        html_example += token_activations_to_html(tokens, steering_coeffs, max(max(steering_coeffs), 1e-6), colormap="diverging_zero_centered")
        
        if hasattr(intermediate_results[idx][layer], "concept_presences"):
            concept_presences = intermediate_results[idx][layer].concept_presence_adjustments[0, :]
            html_example += "<h4>Concept Presence Adjustments</h4>"
            html_example += token_activations_to_html(tokens, concept_presences, max(max(concept_presences), 1e-6), colormap="diverging_zero_centered")
        
        html_example += "<hr>"
        return html_example
    html_doc = ""
    for i in range(3):
        html_pos_example = _create_html_for_example(i, positive=True)
        html_neg_example = _create_html_for_example(i, positive=False)
        html_example = html_pos_example + html_neg_example
        html_doc += html_example
    if output_html_file:
        with open(output_html_file, "w") as f:
            f.write(html_doc)
    return html_doc