# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import html


def clean_token(token):
    return token.replace("Ġ", " ").replace("▁", " ").replace('Ċ', '\n').replace('ĉ', '\t')

def highlight_token(token, feature_value: float, max_feature_value: float, colormap="green", intensity_threshold=0.8):
    """
    Highlight a token based on its feature value using a specified colormap.
    """
    #if feature_value == 0:
    #    return token   # or html.escape(clean_token(token))
        
    intensity = feature_value / max_feature_value
    
    if colormap == "diverging":
        # Diverging colormap: blue to transparent to red
        # Normalize to [-1, 1] range
        norm_value = 2 * intensity - 1
        abs_value = abs(norm_value)
        # Alpha is lowest at center (0), highest at extremes
        alpha = abs_value
        if norm_value < 0:  # Blue for negative
            color = f'rgba(0,0,{int(255 * abs_value)},{alpha})'
            text_color = "white" if abs_value > 0.5 else "black"
        else:  # Red for positive
            color = f'rgba({int(255 * abs_value)},0,0,{alpha})'
            text_color = "white" if abs_value > 0.5 else "black"
    elif colormap == "diverging_zero_centered":
        # Diverging colormap with transparent center: blue for negative, red for positive
        # Alpha proportional to absolute feature value (0 at center, 1 at extremes)
        alpha = abs(intensity)
        if feature_value < 0:  # Blue for negative
            color = f'rgba(0,0,255,{alpha})'
            text_color = "white" if alpha > 0.5 else "black"
        else:  # Red for positive
            color = f'rgba(255,0,0,{alpha})'
            text_color = "white" if alpha > 0.5 else "black"
    elif colormap == "diverging_red_green":
        # Diverging colormap: red for negative, green for positive
        # Diverging colormap: blue to transparent to red
        # Normalize to [-1, 1] range
        norm_value = 2 * intensity - 1
        abs_value = abs(norm_value)
        # Alpha is lowest at center (0), highest at extremes
        alpha = abs_value
        if norm_value < 0:  # Red for negative
            color = f'rgba(255,0,0,{alpha})'
            text_color = "white" if alpha > 0.5 else "black"
        else:  # Green for positive
            color = f'rgba(0,255,0,{alpha})'
            text_color = "black"
    
    else:  # Default to green
        color = f'rgba(0,{int(255 * intensity)},0,{intensity})'
        text_color = "white" if intensity > intensity_threshold else "black"
        
    highlighted_token = f'<span style="background-color:{color}; color:{text_color}; border: 1px solid black; padding: 0.5px; margin-top: 4px; margin-bottom: 4px" title="Feature Value: {feature_value:.2f}">{html.escape(clean_token(token))}</span>'
    
    return highlighted_token

def token_activations_to_html(tokens, feature_values, max_feature_value, colormap="green", padding_bottom="10px", intensity_threshold=0.8):
    """
    Convert tokens and their activation values into an HTML string with highlighting.
    
    Args:
        tokens: List of token strings
        feature_values: List of activation values as floats
        max_feature_value: Maximum feature value for normalization
        
    Returns:
        HTML string with highlighted tokens
    """
    if len(tokens) != len(feature_values):
        raise ValueError("Tokens and feature values must have the same length.")
    highlighted_tokens = ["<p style=\"padding-bottom: 10px;\">"]
    for i, token in enumerate(tokens):
        feature_value = feature_values[i]
        highlighted_token = highlight_token(token, feature_value, max_feature_value, colormap=colormap, intensity_threshold=intensity_threshold)
        highlighted_tokens.append(highlighted_token)
    highlighted_tokens.append("</p>")
    return " ".join(highlighted_tokens)
