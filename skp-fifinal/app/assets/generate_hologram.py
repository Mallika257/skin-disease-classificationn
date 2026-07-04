import math
import os

def generate_svg(output_path):
    # Setup dimensions
    width, height = 500, 500
    
    # Define main points of the face profile in 2D (front outline)
    # The profile faces left (towards X decreases)
    profile_points = [
        (255, 90),   # Top of head / hairline
        (230, 110),  # Upper forehead
        (210, 140),  # Lower forehead
        (205, 170),  # Brow
        (215, 185),  # Nose bridge
        (175, 205),  # Nose tip
        (190, 225),  # Nose base
        (202, 235),  # Subnasale / upper lip start
        (190, 245),  # Upper lip
        (188, 255),  # Mouth center
        (195, 265),  # Lower lip
        (185, 285),  # Chin tip
        (205, 310),  # Chin base
        (225, 335),  # Jaw line start
        (245, 365),  # Throat / front neck
        (255, 395),  # Base of neck front
    ]
    
    # Back of head points (skull)
    back_points = [
        (255, 90),   # Top of head
        (290, 95),   # Top back
        (335, 120),  # Upper back skull
        (365, 160),  # Mid back skull
        (375, 210),  # Occipital protuberance
        (365, 260),  # Lower back skull
        (340, 310),  # Neck back upper
        (310, 355),  # Neck back lower
        (295, 395),  # Base of neck back
    ]
    
    # Interpolate curves to get a smooth, dense set of points
    def interpolate_points(points, num_segments=30):
        interpolated = []
        for i in range(len(points) - 1):
            p0 = points[max(0, i-1)]
            p1 = points[i]
            p2 = points[i+1]
            p3 = points[min(len(points)-1, i+2)]
            
            for t_idx in range(num_segments if i < len(points)-2 else num_segments + 1):
                t = t_idx / num_segments
                # Catmull-Rom spline interpolation
                t2 = t * t
                t3 = t2 * t
                
                x = 0.5 * ((2 * p1[0]) +
                           (-p0[0] + p2[0]) * t +
                           (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
                           (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
                y = 0.5 * ((2 * p1[1]) +
                           (-p0[1] + p2[1]) * t +
                           (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
                           (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
                
                interpolated.append((x, y))
        return interpolated

    front_dense = interpolate_points(profile_points, 40)
    back_dense = interpolate_points(back_points, 40)
    
    # We want to create a 3D wireframe feel by creating multiple vertical profile slices
    # representing different depth offsets (Z).
    # Slice 0 is the midline (Z=0).
    # Slices 1 and 2 are shifted in Z (to the sides of the head).
    # Since we want a three-quarter view, we project Z to 2D.
    # Let's rotate by an angle `theta` around the Y-axis.
    # X' = X * cos(theta) - Z * sin(theta)
    # Z' = X * sin(theta) + Z * cos(theta)
    # Y' = Y
    # And then we shift to fit our canvas.
    
    theta_deg = 28  # Three-quarter angle
    theta = math.radians(theta_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    
    # Origin of rotation in X (approx center of head)
    cx_rot = 270
    
    def project_3d(x, y, z):
        # Shift origin to rotation center
        x_rel = x - cx_rot
        # Rotate around Y-axis
        x_rot = x_rel * cos_t - z * sin_t
        z_rot = x_rel * sin_t + z * cos_t
        # Apply perspective or flat orthographic projection
        # We can also add a slight Y rotation for tilted head
        x_proj = x_rot + cx_rot
        y_proj = y - 0.08 * z_rot # Subtle tilt
        return x_proj, y_proj, z_rot

    # Slices in Z (depth)
    # The head width is roughly 120 pixels, so Z goes from -60 to 60.
    z_slices = [-60, -45, -30, -15, 0, 15, 30, 45, 60]
    
    # For each Z slice, we define a profile outline.
    # The profile outline is a blend between the front_dense (left) and back_dense (right) outline.
    # As Z goes outward (positive or negative), the slice shrinks in width and morphs.
    # A simple way to morph a head shape is:
    # A point on the slice at fraction `t` along the perimeter is:
    # Blend between front_dense[t] and back_dense[t] scaled by width(Z).
    
    slices_data = []
    
    num_points = min(len(front_dense), len(back_dense))
    
    for z in z_slices:
        slice_points = []
        # Width factor (skull gets narrower at the sides)
        # Max width of head is 140, so z=60 is near the edge.
        # factor = sqrt(1 - (z/75)^2)
        z_ratio = z / 75.0
        width_factor = math.sqrt(max(0.0, 1.0 - z_ratio * z_ratio))
        
        # Slices on the side should shrink slightly
        for i in range(num_points):
            f_pt = front_dense[i]
            b_pt = back_dense[i]
            
            # Interpolate between front and back to create intermediate curves if needed,
            # but to represent a set of slices from front to back, we can model the head as:
            # For a given Z, the front points are shifted right, the back points are shifted left.
            # Actually, let's model each slice as its own front-to-back loop!
            # A slice is composed of front_dense and back_dense, but scaled in X relative to center.
            
            # Center of the skull in X for this Y
            y_curr = f_pt[1]
            x_center = (f_pt[0] + b_pt[0]) / 2.0
            
            # Left (front) point for this slice:
            x_lf = x_center - (x_center - f_pt[0]) * width_factor
            # Right (back) point for this slice:
            x_rt = x_center + (b_pt[0] - x_center) * width_factor
            
            # Project these points into 2D using Z
            proj_lf_x, proj_lf_y, _ = project_3d(x_lf, f_pt[1], z)
            proj_rt_x, proj_rt_y, _ = project_3d(x_rt, b_pt[1], z)
            
            slice_points.append(((proj_lf_x, proj_lf_y), (proj_rt_x, proj_rt_y)))
            
        slices_data.append((z, slice_points))

    # Now let's build the SVG content
    svg = []
    svg.append('<svg viewBox="0 0 500 500" fill="none" xmlns="http://www.w3.org/2000/svg" style="width: 100%; height: auto; max-width: 500px; display: block; margin: auto; overflow: visible;">')
    
    # 1. Defs
    svg.append('  <defs>')
    # Glow filter
    svg.append('    <filter id="glow-filter" x="-30%" y="-30%" width="160%" height="160%" filterUnits="userSpaceOnUse">')
    svg.append('      <feGaussianBlur stdDeviation="6" result="blur" />')
    svg.append('      <feMerge>')
    svg.append('        <feMergeNode in="blur" />')
    svg.append('        <feMergeNode in="SourceGraphic" />')
    svg.append('      </feMerge>')
    svg.append('    </filter>')
    # Subtle glow filter
    svg.append('    <filter id="subtle-glow" x="-20%" y="-20%" width="140%" height="140%" filterUnits="userSpaceOnUse">')
    svg.append('      <feGaussianBlur stdDeviation="3" result="blur" />')
    svg.append('      <feMerge>')
    svg.append('        <feMergeNode in="blur" />')
    svg.append('        <feMergeNode in="SourceGraphic" />')
    svg.append('      </feMerge>')
    svg.append('    </filter>')
    # Platform radial gradient
    svg.append('    <radialGradient id="platform-glow" cx="250" cy="425" r="160" gradientUnits="userSpaceOnUse">')
    svg.append('      <stop offset="0%" stop-color="#14B8A6" stop-opacity="0.35" />')
    svg.append('      <stop offset="45%" stop-color="#3B82F6" stop-opacity="0.15" />')
    svg.append('      <stop offset="100%" stop-color="#0F172A" stop-opacity="0" />')
    svg.append('    </radialGradient>')
    # Platform glass fill
    svg.append('    <radialGradient id="platform-fill" cx="250" cy="425" r="140" gradientUnits="userSpaceOnUse">')
    svg.append('      <stop offset="0%" stop-color="#1E293B" stop-opacity="0.7" />')
    svg.append('      <stop offset="80%" stop-color="#0F172A" stop-opacity="0.9" />')
    svg.append('      <stop offset="100%" stop-color="#3B82F6" stop-opacity="0.3" />')
    svg.append('    </radialGradient>')
    # Blue wireframe gradient
    svg.append('    <linearGradient id="blue-neon-grad" x1="150" y1="100" x2="350" y2="400" gradientUnits="userSpaceOnUse">')
    svg.append('      <stop offset="0%" stop-color="#3B82F6" stop-opacity="0.85" />')
    svg.append('      <stop offset="60%" stop-color="#14B8A6" stop-opacity="0.9" />')
    svg.append('      <stop offset="100%" stop-color="#3B82F6" stop-opacity="0.4" />')
    svg.append('    </linearGradient>')
    # Secondary gradient for depth
    svg.append('    <linearGradient id="deep-blue-grad" x1="150" y1="100" x2="350" y2="400" gradientUnits="userSpaceOnUse">')
    svg.append('      <stop offset="0%" stop-color="#1D4ED8" stop-opacity="0.4" />')
    svg.append('      <stop offset="100%" stop-color="#1E3A8A" stop-opacity="0.15" />')
    svg.append('    </linearGradient>')
    # Scan line gradient
    svg.append('    <linearGradient id="scan-line-grad" x1="100" y1="0" x2="400" y2="0" gradientUnits="userSpaceOnUse">')
    svg.append('      <stop offset="0%" stop-color="#14B8A6" stop-opacity="0" />')
    svg.append('      <stop offset="25%" stop-color="#14B8A6" stop-opacity="0.6" />')
    svg.append('      <stop offset="50%" stop-color="#FFFFFF" stop-opacity="0.95" />')
    svg.append('      <stop offset="75%" stop-color="#14B8A6" stop-opacity="0.6" />')
    svg.append('      <stop offset="100%" stop-color="#14B8A6" stop-opacity="0" />')
    svg.append('    </linearGradient>')
    svg.append('  </defs>')
    
    # 2. Hologram Projector Ambient Glow
    svg.append('  <ellipse cx="250" cy="425" rx="170" ry="25" fill="url(#platform-glow)" />')
    
    # Projection Rays from platform to face
    svg.append('  <g stroke="url(#blue-neon-grad)" stroke-width="0.5" opacity="0.12" style="mix-blend-mode: plus-lighter;">')
    for x_val in range(130, 380, 20):
        # Ray lines starting from platform going towards the face base
        svg.append(f'    <line x1="{x_val}" y1="425" x2="{250 + 0.3 * (x_val - 250)}" y2="350" />')
        svg.append(f'    <line x1="{x_val}" y1="425" x2="{250 + 0.4 * (x_val - 250)}" y2="280" />')
    svg.append('  </g>')
    
    # 3. Hologram Platform (Projector base)
    svg.append('  <!-- Futuristic Projection Platform -->')
    svg.append('  <ellipse cx="250" cy="425" rx="140" ry="20" fill="url(#platform-fill)" stroke="#3B82F6" stroke-width="2" filter="url(#subtle-glow)" class="hologram-platform" />')
    svg.append('  <ellipse cx="250" cy="425" rx="125" ry="17" stroke="#14B8A6" stroke-width="1.2" stroke-dasharray="10 5" opacity="0.75" />')
    svg.append('  <ellipse cx="250" cy="425" rx="100" ry="13" stroke="#FFFFFF" stroke-width="0.75" stroke-dasharray="4 4" opacity="0.4" />')
    
    # 4. Neural Network background particles (drifting slowly behind)
    # We will generate a static set of background particles with special CSS classes.
    # The CSS file will animate their translation and opacity.
    svg.append('  <!-- Background Neural Particles -->')
    particles = [
        (80, 160, 2, "0.15", "1s"),
        (100, 220, 2.5, "0.2", "3s"),
        (120, 120, 1.5, "0.12", "0s"),
        (70, 320, 3, "0.18", "4.5s"),
        (130, 360, 2, "0.14", "2s"),
        (380, 100, 2.5, "0.18", "1.5s"),
        (420, 180, 3, "0.22", "3.5s"),
        (400, 290, 2, "0.15", "0.5s"),
        (440, 340, 1.5, "0.1", "2.5s"),
        (370, 380, 2.5, "0.16", "5s")
    ]
    svg.append('  <g class="neural-particles-group" stroke="#3B82F6" stroke-width="0.5" opacity="0.4">')
    # Draw connections
    svg.append('    <line x1="80" y1="160" x2="100" y2="220" opacity="0.15" class="particle-link-1" />')
    svg.append('    <line x1="100" y1="220" x2="130" y2="360" opacity="0.1" class="particle-link-2" />')
    svg.append('    <line x1="80" y1="160" x2="120" y2="120" opacity="0.15" class="particle-link-3" />')
    svg.append('    <line x1="380" y1="100" x2="420" y2="180" opacity="0.15" class="particle-link-4" />')
    svg.append('    <line x1="420" y1="180" x2="400" y2="290" opacity="0.1" class="particle-link-5" />')
    svg.append('    <line x1="400" y1="290" x2="440" y2="340" opacity="0.12" class="particle-link-6" />')
    
    # Draw particle dots
    for idx, (px, py, pr, p_op, p_delay) in enumerate(particles):
        svg.append(f'    <circle cx="{px}" cy="{py}" r="{pr}" fill="#14B8A6" opacity="{p_op}" class="particle-dot-{idx+1}" style="animation-delay: {p_delay};" />')
    svg.append('  </g>')

    # 5. Holographic Wireframe Head Group (floating & scaling in CSS)
    svg.append('  <!-- Holographic Head Core -->')
    svg.append('  <g class="hologram-head-group">')
    
    # Inner face outline for double-layer 3D volume effect
    svg.append('    <!-- Inner Volume Face Outline (Double-layered 3D depth) -->')
    # Draw front and back outlines of the middle slice (Z=0) slightly scaled and shifted
    mid_idx = len(z_slices) // 2
    _, mid_points = slices_data[mid_idx]
    
    svg.append('    <path d="M ' + ' L '.join(f"{pt[0][0]*0.97 + 10:.2f},{pt[0][1]*0.97 + 12:.2f}" for pt in mid_points) + '" stroke="url(#deep-blue-grad)" stroke-width="1.5" fill="none" opacity="0.5" />')
    svg.append('    <path d="M ' + ' L '.join(f"{pt[1][0]*0.97 + 10:.2f},{pt[1][1]*0.97 + 12:.2f}" for pt in mid_points) + '" stroke="url(#deep-blue-grad)" stroke-width="1.2" fill="none" opacity="0.4" />')

    # Draw vertical slices (Z-contour outlines)
    svg.append('    <!-- Vertical Depth Contour Profiles -->')
    for z, pts in slices_data:
        # Determine stroke weight and opacity based on depth Z (Z=0 is the center, outermost are thinner/fainter)
        z_abs = abs(z)
        if z == 0:
            stroke_width = 2.0
            opacity = 0.85
            stroke_color = "url(#blue-neon-grad)"
            filter_str = ' filter="url(#subtle-glow)"'
        else:
            stroke_width = 1.0 + 0.8 * (1.0 - z_abs / 75.0)
            opacity = 0.3 + 0.45 * (1.0 - z_abs / 75.0)
            stroke_color = "url(#blue-neon-grad)"
            filter_str = ""
            
        # Draw front side of slice
        svg.append(f'    <path d="M ' + ' L '.join(f"{pt[0][0]:.2f},{pt[0][1]:.2f}" for pt in pts) + f'" stroke="{stroke_color}" stroke-width="{stroke_width:.2f}" fill="none" opacity="{opacity:.2f}"{filter_str} />')
        # Draw back side of slice
        svg.append(f'    <path d="M ' + ' L '.join(f"{pt[1][0]:.2f},{pt[1][1]:.2f}" for pt in pts) + f'" stroke="{stroke_color}" stroke-width="{stroke_width * 0.8:.2f}" fill="none" opacity="{opacity * 0.7:.2f}" />')

    # Draw horizontal contour cross-sections (slices along Y axis)
    # We will connect the points across all Z slices for a subset of Y values.
    # This creates the horizontal lines wrapping around the face shape!
    svg.append('    <!-- Horizontal Grid Contour Wrapping Lines -->')
    y_connect_indices = range(0, num_points, 4) # Connect every 4th point along the height
    for y_idx in y_connect_indices:
        # Front surface horizontal line
        front_line_pts = []
        # Back surface horizontal line
        back_line_pts = []
        for z_idx in range(len(z_slices)):
            _, pts = slices_data[z_idx]
            front_line_pts.append(pts[y_idx][0])
            back_line_pts.append(pts[y_idx][1])
            
        # Draw the curve connecting these points
        svg.append('    <path d="M ' + ' L '.join(f"{pt[0]:.2f},{pt[1]:.2f}" for pt in front_line_pts) + '" stroke="url(#blue-neon-grad)" stroke-width="0.8" fill="none" opacity="0.45" />')
        svg.append('    <path d="M ' + ' L '.join(f"{pt[0]:.2f},{pt[1]:.2f}" for pt in back_line_pts) + '" stroke="url(#blue-neon-grad)" stroke-width="0.6" fill="none" opacity="0.3" />')

    # Draw a Brain Neural Cluster inside the head
    # Let's define the brain region in the upper back skull area: Y around 110-220, X around 260-350.
    svg.append('    <!-- Glowing Active Neural Network in Brain Area -->')
    brain_nodes = [
        (260, 150, 0),
        (280, 130, 1),
        (310, 120, 2),
        (335, 140, 3),
        (300, 160, 4),
        (275, 185, 5),
        (315, 180, 6),
        (340, 185, 7),
        (295, 210, 8),
        (325, 215, 9),
        (350, 220, 10),
    ]
    brain_connections = [
        (0, 1), (1, 2), (2, 3), (0, 4), (1, 4), (2, 4), (3, 6), (2, 6),
        (4, 5), (4, 6), (5, 8), (6, 8), (6, 9), (7, 6), (7, 10), (9, 10), (8, 9)
    ]
    # Rotate the brain nodes as well so they sit properly inside the 3D head volume
    proj_brain_nodes = []
    for bx, by, bid in brain_nodes:
        # Give them some Z depth (spread around center of skull)
        bz = -35 + (bid % 3) * 35 # Z spread from -35 to 35
        pbx, pby, pbz = project_3d(bx, by, bz)
        proj_brain_nodes.append((pbx, pby))
        
    svg.append('    <g stroke="#14B8A6" stroke-width="0.6" opacity="0.35">')
    for n1, n2 in brain_connections:
        p1 = proj_brain_nodes[n1]
        p2 = proj_brain_nodes[n2]
        svg.append(f'      <line x1="{p1[0]:.2f}" y1="{p1[1]:.2f}" x2="{p2[0]:.2f}" y2="{p2[1]:.2f}" />')
    svg.append('    </g>')
    
    # Pulsing brain nodes
    for idx, (bx, by) in enumerate(proj_brain_nodes):
        node_delay = f"{(idx * 0.3) % 2.0:.1f}s"
        node_color = "#3B82F6" if idx % 2 == 0 else "#14B8A6"
        node_r = 3.5 if idx % 3 == 0 else 2.5
        svg.append(f'    <circle cx="{bx:.2f}" cy="{by:.2f}" r="{node_r}" fill="{node_color}" class="brain-node-pulse" style="animation-delay: {node_delay};" filter="url(#subtle-glow)" opacity="0.8" />')

    # Draw Face Scanner Nodes at key intersections (eyes, nose, cheeks) for technical look
    svg.append('    <!-- Technical Neural Node Landmarks -->')
    landmark_indices = [5, 10, 16, 24, 32, 40]
    for z_idx in [2, 4, 6]:  # A few Z slices
        _, pts = slices_data[z_idx]
        for l_idx in landmark_indices:
            # Front face node
            pt_f = pts[l_idx][0]
            # Back face node
            pt_b = pts[l_idx][1]
            
            # Draw pulsing dots on front face landmarks
            svg.append(f'    <circle cx="{pt_f[0]:.2f}" cy="{pt_f[1]:.2f}" r="3" fill="#14B8A6" class="landmark-node" style="animation-delay: {(l_idx*0.2 + z_idx*0.4)%3.0:.1f}s" />')
            # Draw smaller dots on back face
            svg.append(f'    <circle cx="{pt_b[0]:.2f}" cy="{pt_b[1]:.2f}" r="2" fill="#3B82F6" opacity="0.5" />')

    svg.append('  </g>') # End of hologram-head-group
    
    # 6. Concentric Scanner Rings (MRI Scanner effect)
    svg.append('  <!-- 3D Concentric Scanner Rings (Tilted & rotating) -->')
    # We create exactly 5 concentric rings. Each ring is tilted. We will rotate them using CSS.
    # Center of head is approx (270, 240)
    rings = [
        # cx, cy, rx, ry, rotate_deg, stroke, opacity, direction_class
        (265, 235, 175, 45, -25, "#3B82F6", "0.6", "scanner-ring-1"), # Clockwise, outer
        (265, 235, 160, 38, 20, "#14B8A6", "0.7", "scanner-ring-2"),  # Counter-clockwise
        (265, 235, 142, 32, -10, "#FFFFFF", "0.45", "scanner-ring-3"), # Clockwise, middle
        (265, 235, 125, 26, 35, "#3B82F6", "0.55", "scanner-ring-4"),  # Counter-clockwise
        (265, 235, 105, 20, -5, "#14B8A6", "0.65", "scanner-ring-5")   # Clockwise, inner
    ]
    for cx, cy, rx, ry, rot_deg, color, op, r_class in rings:
        svg.append(f'  <g transform="translate({cx}, {cy}) rotate({rot_deg}) translate(-{cx}, -{cy})" class="{r_class}">')
        svg.append(f'    <ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" stroke="{color}" stroke-width="1.2" stroke-dasharray="12 10" opacity="{op}" filter="url(#subtle-glow)" />')
        svg.append('  </g>')

    # 7. Thin Cyan Scanner Beam (moves vertically across the face every 6s)
    # Target range for sweep: Y from 90 to 395
    svg.append('  <!-- Face Scanner Laser Sweep -->')
    svg.append('  <g class="scanner-sweep-group">')
    svg.append('    <line class="scanner-sweep-line" x1="100" y1="0" x2="400" y2="0" stroke="url(#scan-line-grad)" stroke-width="2.5" filter="url(#glow-filter)" />')
    svg.append('  </g>')

    # 8. Floating Holographic AI Cube (Top-Right)
    svg.append('  <!-- Floating Holographic AI Cube -->')
    svg.append('  <g class="ai-cube-floating-group">')
    svg.append('    <!-- Isometric Transparent Cube Structure -->')
    # Center of cube at (395, 145)
    ccx, ccy = 395, 145
    # Define cube faces
    svg.append(f'    <g class="ai-cube-rotation-group" transform-origin="{ccx} {ccy}">')
    # Draw isometric faces using path (with blue neon glow)
    # Top face
    svg.append(f'      <path d="M {ccx} {ccy-20} L {ccx+22} {ccy-10} L {ccx} {ccy} L {ccx-22} {ccy-10} Z" fill="#0F172A" fill-opacity="0.45" stroke="#3B82F6" stroke-width="1" />')
    # Left face
    svg.append(f'      <path d="M {ccx-22} {ccy-10} L {ccx} {ccy} L {ccx} {ccy+20} L {ccx-22} {ccy+10} Z" fill="#0F172A" fill-opacity="0.6" stroke="#3B82F6" stroke-width="1" />')
    # Right face
    svg.append(f'      <path d="M {ccx+22} {ccy-10} L {ccx} {ccy} L {ccx} {ccy+20} L {ccx+22} {ccy+10} Z" fill="#1E293B" fill-opacity="0.6" stroke="#3B82F6" stroke-width="1" />')
    # Neon core
    svg.append(f'      <circle cx="{ccx}" cy="{ccy+5}" r="6" fill="#14B8A6" opacity="0.8" filter="url(#glow-filter)" class="cube-core-pulse" />')
    # Core text
    svg.append(f'      <text x="{ccx}" y="{ccy+8}" fill="#FFFFFF" font-family="system-ui, sans-serif" font-size="8.5" font-weight="900" text-anchor="middle" letter-spacing="-0.5" opacity="0.95">AI</text>')
    svg.append('    </g>')
    svg.append('  </g>')

    # 9. Decorative medical cross marks (glowing in corners)
    svg.append('  <!-- Decorative Medical Accents -->')
    svg.append('  <g stroke="#14B8A6" stroke-width="1.5" opacity="0.65" stroke-linecap="round">')
    # Top-Left cross
    svg.append('    <path d="M 90 100 H 98 M 94 96 V 104" />')
    # Bottom-Right cross
    svg.append('    <path d="M 390 380 H 398 M 394 376 V 384" />')
    svg.append('  </g>')
    
    svg.append('</svg>')
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write('\n'.join(svg))
    print(f"Hologram SVG generated successfully at {output_path}")

if __name__ == "__main__":
    generate_svg("c:/Users/ASUS/Desktop/SkinPrj/app/assets/hero_hologram.svg")
