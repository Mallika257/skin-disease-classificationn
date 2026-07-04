import os
import tempfile
import datetime
from typing import Dict, Any, Tuple, Optional
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    KeepTogether,
    HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY

def generate_pdf_report(
    prediction_result: Dict[str, Any],
    original_image_np: Any,
    overlay_image_np: Any,
    timestamp: str,
    image_name: str
) -> bytes:
    """Generates a professional patient-facing PDF skin condition classification report.
    
    Saves temporary image files to place them side-by-side in a layout grid,
    builds a structured PDF with custom tables and medical branding, and returns the PDF bytes.
    """
    # Step 7: Validate prediction exists, confidence exists, top-3 predictions exist
    if not prediction_result or "predicted_class" not in prediction_result or "confidence" not in prediction_result or "top3" not in prediction_result:
        raise ValueError("Cannot generate PDF report: prediction result data is incomplete or missing.")

    pred_class_name = prediction_result["predicted_class"]
    confidence = prediction_result["confidence"]
    top3 = prediction_result["top3"]
    
    # Define confidence description based on logic
    if confidence >= 0.80:
        confidence_text = "High Confidence"
        confidence_color = '#15803d' # Green
    elif confidence >= 0.60:
        confidence_text = "Moderate Confidence"
        confidence_color = '#d97706' # Orange
    else:
        confidence_text = "Low Confidence"
        confidence_color = '#b91c1c' # Red

    # Temp files for images
    temp_dir = tempfile.gettempdir()
    orig_temp_path = os.path.join(temp_dir, f"temp_orig_{timestamp.replace(' ', '_').replace(':', '-')}.png")
    over_temp_path = os.path.join(temp_dir, f"temp_over_{timestamp.replace(' ', '_').replace(':', '-')}.png")
    
    # Save the numpy arrays to temp files using PIL if they exist
    if original_image_np is not None:
        PILImage.fromarray(original_image_np).save(orig_temp_path)
        
    has_overlay = overlay_image_np is not None
    if has_overlay:
        PILImage.fromarray(overlay_image_np).save(over_temp_path)

    # Output bytes buffer
    pdf_buffer = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    pdf_path = pdf_buffer.name
    pdf_buffer.close()

    try:
        # Document Setup (margins = 0.5 in)
        doc = SimpleDocTemplate(
            pdf_path,
            pagesize=letter,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=36
        )
        
        story = []
        
        # Styles
        styles = getSampleStyleSheet()
        
        # Custom styles to avoid registry conflicts
        title_style = ParagraphStyle(
            'DocTitle',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=18,
            leading=22,
            textColor=colors.HexColor('#0f172a'),
            spaceAfter=4
        )
        
        subtitle_style = ParagraphStyle(
            'DocSubtitle',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=9,
            leading=12,
            textColor=colors.HexColor('#64748b'),
            spaceAfter=12
        )
        
        heading_style = ParagraphStyle(
            'SectionHeading',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=11,
            leading=14,
            textColor=colors.HexColor('#1e3a8a'),
            spaceAfter=6,
            spaceBefore=10
        )
        
        body_style = ParagraphStyle(
            'BodyTextCustom',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=9,
            leading=13,
            textColor=colors.HexColor('#334155')
        )
        
        body_bold = ParagraphStyle(
            'BodyTextBoldCustom',
            parent=body_style,
            fontName='Helvetica-Bold'
        )
        
        disclaimer_style = ParagraphStyle(
            'DisclaimerCustom',
            parent=styles['Normal'],
            fontName='Helvetica-Oblique',
            fontSize=8,
            leading=11,
            textColor=colors.HexColor('#475569'),
            alignment=TA_JUSTIFY
        )

        # Header Band
        story.append(Paragraph("🩺 SKIN CONDITION CLASSIFICATION REPORT", title_style))
        story.append(Paragraph("AI-assisted clinical decision-support prototype | Research & Educational Use Only", subtitle_style))
        story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#e2e8f0'), spaceAfter=10))

        # 1. Classification Summary
        story.append(Paragraph("1. Classification Summary", heading_style))
        meta_data = [
            [Paragraph("Report Timestamp:", body_bold), Paragraph(timestamp, body_style)],
            [Paragraph("Source File Name:", body_bold), Paragraph(image_name, body_style)],
            [Paragraph("Classification Engine:", body_bold), Paragraph("AI Classification Model (EfficientNetB0 Backbone)", body_style)],
            [Paragraph("Analysis Method:", body_bold), Paragraph("AI Attention Visualization (Grad-CAM)", body_style)],
        ]
        meta_table = Table(meta_data, colWidths=[1.6*inch, 2.1*inch])
        meta_table.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('BOTTOMPADDING', (0,0), (-1,-1), 4),
            ('TOPPADDING', (0,0), (-1,-1), 4),
        ]))

        pred_data = [
            [Paragraph("CLASSIFICATION OUTCOME", ParagraphStyle('OutcomeTitle', parent=body_bold, textColor=colors.HexColor('#1e3a8a'), fontSize=8))],
            [Paragraph(f"<b>{pred_class_name}</b>", ParagraphStyle('OutcomeClass', parent=body_bold, fontSize=12, leading=14, textColor=colors.HexColor('#0f172a')))],
            [Paragraph("15-Class Condition Classifier", ParagraphStyle('OutcomeSub', parent=body_style, fontSize=8))],
        ]
        pred_table = Table(pred_data, colWidths=[3.4*inch])
        pred_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f8fafc')),
            ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#cbd5e1')),
            ('PADDING', (0,0), (-1,-1), 8),
            ('TOPPADDING', (0,0), (-1,0), 6),
            ('BOTTOMPADDING', (0,-1), (-1,-1), 6),
        ]))

        top_grid = Table([[meta_table, pred_table]], colWidths=[3.8*inch, 3.7*inch])
        top_grid.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'TOP'),
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ]))
        story.append(top_grid)
        story.append(Spacer(1, 4))

        # 2. Confidence Analysis
        story.append(Paragraph("2. Confidence Analysis", heading_style))
        conf_data = [
            [Paragraph("Model Confidence Value:", body_bold), Paragraph(f"<b>{confidence:.2%}</b>", body_style)],
            [Paragraph("Confidence Category:", body_bold), Paragraph(f"<font color='{confidence_color}'><b>{confidence_text}</b></font>", body_style)],
            [Paragraph("Category Thresholds:", body_bold), Paragraph("High Confidence (&ge;80%) | Moderate Confidence (60-79%) | Low Confidence (&lt;60%)", body_style)]
        ]
        conf_table = Table(conf_data, colWidths=[1.8*inch, 5.7*inch])
        conf_table.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('BOTTOMPADDING', (0,0), (-1,-1), 4),
            ('TOPPADDING', (0,0), (-1,-1), 4),
            ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f8fafc')),
            ('PADDING', (0,0), (-1,-1), 6),
        ]))
        story.append(conf_table)
        story.append(Spacer(1, 6))

        # 3. Top Differential Predictions
        story.append(Paragraph("3. Top Differential Predictions", heading_style))
        table_headers = [
            Paragraph("Rank", body_bold), 
            Paragraph("Predicted Skin Condition Category", body_bold), 
            Paragraph("Model Confidence / Probability", body_bold)
        ]
        table_rows = [table_headers]
        for idx, item in enumerate(top3, 1):
            table_rows.append([
                Paragraph(str(idx), body_style),
                Paragraph(item["class_name"], body_style),
                Paragraph(f"{item['probability']:.2%}", body_style)
            ])
            
        top3_table = Table(table_rows, colWidths=[1.0*inch, 4.0*inch, 2.5*inch])
        top3_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e2e8f0')),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('BOTTOMPADDING', (0,0), (-1,-1), 4),
            ('TOPPADDING', (0,0), (-1,-1), 4),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f8fafc')]),
            ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
            ('LINEBELOW', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ]))
        story.append(top3_table)
        story.append(Spacer(1, 8))

        # 4. AI Attention Visualization (Grad-CAM)
        story.append(Paragraph("4. AI Attention Visualization (Grad-CAM)", heading_style))
        story.append(Paragraph(
            "Grad-CAM highlights image regions that most influenced the model's classification decision. "
            "Red and yellow regions indicate stronger influence on the prediction. Blue and green regions indicate lower influence. "
            "This visualization improves transparency by revealing where the neural network focused during analysis. "
            "The visualization should not be interpreted as a clinical diagnosis.", body_style))
        story.append(Spacer(1, 4))

        if has_overlay:
            # Build Flowable Images
            img_w, img_h = 3.2*inch, 2.4*inch
            orig_img_flow = Image(orig_temp_path, width=img_w, height=img_h)
            over_img_flow = Image(over_temp_path, width=img_w, height=img_h)

            img_table_data = [
                [orig_img_flow, over_img_flow],
                [Paragraph("<b>Figure A:</b> Original Uploaded Image", ParagraphStyle('Cap1', parent=body_style, alignment=TA_CENTER)), 
                 Paragraph("<b>Figure B:</b> AI Attention Visualization (Grad-CAM)", ParagraphStyle('Cap2', parent=body_style, alignment=TA_CENTER))]
            ]
            img_table = Table(img_table_data, colWidths=[3.75*inch, 3.75*inch])
            img_table.setStyle(TableStyle([
                ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('TOPPADDING', (0,1), (-1,1), 4),
                ('BOX', (0,0), (0,0), 0.5, colors.HexColor('#cbd5e1')),
                ('BOX', (1,0), (1,0), 0.5, colors.HexColor('#cbd5e1')),
                ('LEFTPADDING', (0,0), (-1,-1), 0),
                ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ]))
            story.append(img_table)
        else:
            # Step 7: Insert fallback label
            story.append(Paragraph("<b>Grad-CAM visualization unavailable.</b>", 
                                   ParagraphStyle('UnavailableText', parent=body_style, textColor=colors.HexColor('#b91c1c'), fontName='Helvetica-Bold')))
            if original_image_np is not None:
                img_w, img_h = 3.2*inch, 2.4*inch
                orig_img_flow = Image(orig_temp_path, width=img_w, height=img_h)
                img_table_data = [
                    [orig_img_flow],
                    [Paragraph("<b>Figure A:</b> Original Uploaded Image", ParagraphStyle('Cap1', parent=body_style, alignment=TA_CENTER))]
                ]
                img_table = Table(img_table_data, colWidths=[7.5*inch])
                img_table.setStyle(TableStyle([
                    ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                    ('VALIGN', (0,0), (-1,-1), 'TOP'),
                    ('TOPPADDING', (0,1), (-1,1), 4),
                    ('BOX', (0,0), (0,0), 0.5, colors.HexColor('#cbd5e1')),
                ]))
                story.append(img_table)
                
        story.append(Spacer(1, 8))

        # 5. System Limitations
        story.append(Paragraph("5. System Limitations", heading_style))
        limitations_text = (
            "This AI system is trained strictly on 15 skin condition categories using the reference database and EfficientNetB0 backbone. "
            "Predictions are reliable only within these trained classes. Performance may vary depending on image quality, lighting conditions, "
            "skin tone diversity, resolution, and conditions not represented in the training data. This application is intended strictly "
            "for research, educational, and decision-support purposes only."
        )
        story.append(Paragraph(limitations_text, body_style))
        story.append(Spacer(1, 8))

        # 6. Important Disclaimer
        story.append(Paragraph("6. Important Disclaimer", heading_style))
        disclaimer_text = (
            "<b>IMPORTANT NOTICE:</b> This application provides AI-generated image classification results and visual explanations. "
            "The output should not be interpreted as a medical diagnosis or clinical verification. Clinical assessment by a qualified "
            "dermatologist is required for diagnosis, treatment planning, and healthcare decisions. This tool is intended solely for "
            "educational, research, and decision-support purposes. The system authors do not assume liability for any healthcare decisions "
            "made based on this analysis."
        )
        disclaimer_box_data = [[Paragraph(disclaimer_text, disclaimer_style)]]
        disclaimer_table = Table(disclaimer_box_data, colWidths=[7.5*inch])
        disclaimer_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f1f5f9')),
            ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#cbd5e1')),
            ('PADDING', (0,0), (-1,-1), 6),
            ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ]))
        story.append(disclaimer_table)

        # Build Document
        doc.build(story)
        
        # Read the generated PDF file bytes
        with open(pdf_path, "rb") as pdf_file:
            pdf_bytes = pdf_file.read()
            
        return pdf_bytes

    finally:
        # Direct cleanup of all temporary image files and PDF files
        if original_image_np is not None and os.path.exists(orig_temp_path):
            try:
                os.remove(orig_temp_path)
            except Exception:
                pass
        if has_overlay and os.path.exists(over_temp_path):
            try:
                os.remove(over_temp_path)
            except Exception:
                pass
        if os.path.exists(pdf_path):
            try:
                os.remove(pdf_path)
            except Exception:
                pass
