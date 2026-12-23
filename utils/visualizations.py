"""Plotly figures used by the dashboard."""

import plotly.graph_objects as go


NAVY = "#142B3B"
TEAL = "#218C83"
MUTED = "#71808A"
BORDER = "#E3E9E6"


def base_layout(fig, height=360, margin=None):
    fig.update_layout(
        height=height,
        margin=margin or dict(l=12, r=20, t=28, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Arial, sans-serif", color=NAVY, size=12),
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#EEF2F0", zeroline=False, linecolor=BORDER)
    fig.update_yaxes(showgrid=False, zeroline=False, linecolor=BORDER)
    return fig


def importance_chart(labels, values):
    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker=dict(color=TEAL, line=dict(width=0)),
        text=[f"{value:.4f}" for value in values],
        textposition="outside",
        hovertemplate="%{y}<br>Importance: %{x:.4f}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=11))
    fig.update_xaxes(title="Aggregated impurity importance", range=[0, max(values) * 1.2])
    return base_layout(fig, height=430, margin=dict(l=12, r=55, t=8, b=42))


def confusion_matrix_chart(matrix):
    fig = go.Figure(go.Heatmap(
        z=matrix,
        x=["Rejected", "Approved"],
        y=["Rejected", "Approved"],
        colorscale=[[0, "#EAF3F0"], [1, TEAL]],
        showscale=False,
        text=[[f"{value:,}" for value in row] for row in matrix],
        texttemplate="%{text}",
        textfont=dict(size=18, color=NAVY),
        hovertemplate="Actual %{y}<br>Predicted %{x}<br>Count: %{z:,}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", title="Actual")
    fig.update_xaxes(title="Predicted")
    return base_layout(fig, height=340, margin=dict(l=60, r=18, t=8, b=48))


def comparison_chart(models, metric_names, scores):
    fig = go.Figure()
    colors = [TEAL, "#76AAA2", "#A7C9C3", "#CADBD6"]
    for index, model in enumerate(models):
        fig.add_trace(go.Bar(
            name=model,
            x=metric_names,
            y=scores[index],
            marker_color=colors[index],
            hovertemplate=f"{model}<br>%{{x}}: %{{y:.4f}}<extra></extra>",
        ))
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.16, x=0))
    fig.update_yaxes(range=[0, 1], title="Score")
    return base_layout(fig, height=405, margin=dict(l=42, r=18, t=45, b=45))
