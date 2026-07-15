import os
import re
import json

log_path = r"Z:\ServerSim\03LMB\LH235\Optimization_setup_LMB_LH235_it1\Optimizer\optimization_run_20260713_231210.log"
html_path = r"Z:\ServerSim\03LMB\LH235\Optimization_setup_LMB_LH235_it1\Optimizer\simulation_summary.html"

with open(log_path, 'r', encoding='utf-8', errors='replace') as f:
    log_content = f.read()

blocks = re.findall(r'--- Trial (\d+) ---\s*(.*?)(?=(?:--- Trial \d+ ---)|(?:$))', log_content, re.DOTALL)

trials = []
for trial_id, block in blocks:
    trial_data = {'id': int(trial_id)}
    
    param_match = re.search(r'Testing Parameters:\s*\[(.*?)\]', block)
    if param_match:
        params_str = param_match.group(1)
        for kv in params_str.split(','):
            k, v = kv.split('=')
            trial_data[k.strip()] = float(v.strip())
            
    wear_match = re.search(r'-\s*Wear_depth:\s*([\d\.]+)', block)
    if wear_match: trial_data['wear_depth'] = float(wear_match.group(1))
    
    rev_match = re.search(r'-\s*Completed_Revolutions:\s*([\d\.]+)', block)
    if rev_match: trial_data['revs'] = float(rev_match.group(1))
    
    row_match = re.search(r'-\s*Piston_Txt_Row_Count:\s*([\d\.]+)', block)
    if row_match: trial_data['rows'] = float(row_match.group(1))
    
    if 'revs' in trial_data:
        trials.append(trial_data)

total_sims = len(trials)
rev4_sims = [t for t in trials if t.get('revs', 0) >= 4.0]
rev5_4000_sims = [t for t in trials if t.get('revs', 0) == 5.0 and t.get('rows', 0) >= 4000.0]

def format_data(sims):
    if not sims: return "[]"
    return json.dumps(sims)

# Use raw string for HTML template to avoid brace escaping issues
html_template = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Optimization Simulation Report</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #0f172a;
            --card-bg: #1e293b;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --accent: #3b82f6;
            --success: #10b981;
            --warning: #f59e0b;
        }
        body {
            background-color: var(--bg-color);
            color: var(--text-main);
            font-family: 'Inter', sans-serif;
            margin: 0;
            padding: 40px 20px;
        }
        .container { max-width: 1200px; margin: 0 auto; }
        .header { text-align: center; margin-bottom: 50px; }
        h1 {
            font-size: 2.5rem; font-weight: 700;
            background: linear-gradient(to right, #3b82f6, #8b5cf6);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            margin-bottom: 10px;
        }
        .stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; margin-bottom: 50px; }
        .stat-card { background-color: var(--card-bg); padding: 30px; border-radius: 16px; text-align: center; box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3); border: 1px solid rgba(255,255,255,0.05); }
        .stat-card h3 { color: var(--text-muted); font-size: 1.1rem; margin: 0 0 15px 0; font-weight: 400; }
        .stat-card .value { font-size: 3rem; font-weight: 700; color: var(--text-main); margin: 0; }
        .section { background-color: var(--card-bg); padding: 30px; border-radius: 16px; margin-bottom: 40px; border: 1px solid rgba(255,255,255,0.05); }
        .section h2 { color: var(--accent); margin-top: 0; font-size: 1.5rem; }
        
        .charts-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin-bottom: 30px; }
        .chart-box { background-color: rgba(0,0,0,0.2); border-radius: 12px; padding: 10px; height: 300px; }

        table { width: 100%; border-collapse: collapse; margin-top: 20px; }
        th, td { padding: 12px 15px; text-align: left; border-bottom: 1px solid rgba(255,255,255,0.1); }
        th { background-color: rgba(0,0,0,0.2); color: var(--text-muted); font-weight: 600; }
        tr:hover { background-color: rgba(255,255,255,0.02); }
    </style>
</head>
<body>

<div class="container">
    <div class="header">
        <h1>Simulation Optimization Report</h1>
        <p style="color: var(--text-muted); font-size: 1.2rem;">Custom 100% Locked 3D Spatial View</p>
    </div>

    <div class="stats-grid">
        <div class="stat-card">
            <h3>Total Simulations Ran</h3>
            <p class="value">__TOTAL_SIMS__</p>
        </div>
        <div class="stat-card" style="border-bottom: 4px solid var(--success);">
            <h3>Runs with ≥ 4 Revolutions</h3>
            <p class="value">__REV4_COUNT__</p>
        </div>
        <div class="stat-card" style="border-bottom: 4px solid var(--warning);">
            <h3>5 Revs & ≥ 4000 Rows</h3>
            <p class="value">__REV5_COUNT__</p>
        </div>
    </div>

    <div class="section">
        <h2>Runs Reaching ≥ 4 Revolutions</h2>
        <h3 style="color: #cbd5e1; border-bottom: 1px solid #334155; padding-bottom: 10px;">1. Fixed-Axis 3D View</h3>
        <p style="color: var(--text-muted)">I have completely stripped out the auto-jumping browser axes and drawn <b>custom, permanent axes anchored to one single corner</b>. The axes will NEVER switch sides when you rotate!</p>
        <div id="plot3d_rev4" style="width: 100%; height: 500px; margin-bottom: 40px;"></div>
        
        <h3 style="color: #cbd5e1; border-bottom: 1px solid #334155; padding-bottom: 10px;">2. 2D Parameter Breakdown</h3>
        <div class="charts-grid" id="grid_rev4"></div>
        <div id="table_rev4"></div>
    </div>

    <div class="section">
        <h2>Exceptional Runs: 5 Revolutions & ≥ 4000 Rows</h2>
        <h3 style="color: #cbd5e1; border-bottom: 1px solid #334155; padding-bottom: 10px;">1. Fixed-Axis 3D View</h3>
        <div id="plot3d_rev5_4000" style="width: 100%; height: 500px; margin-bottom: 40px;"></div>
        
        <h3 style="color: #cbd5e1; border-bottom: 1px solid #334155; padding-bottom: 10px;">2. 2D Parameter Breakdown</h3>
        <div class="charts-grid" id="grid_rev5"></div>
        <div id="table_rev5"></div>
    </div>
</div>

<script>
    const dataRev4 = __DATA_REV4__;
    const dataRev5 = __DATA_REV5__;

    function create3DPlot(divId, data) {
        if(data.length === 0) return;

        let xData = data.map(d => d.case);
        let yData = data.map(d => d.DC);
        let zData = data.map(d => d.lsp);
        
        let minX = Math.min(...xData); let maxX = Math.max(...xData);
        let minY = Math.min(...yData); let maxY = Math.max(...yData);
        let minZ = Math.min(...zData); let maxZ = Math.max(...zData);

        // Add 10% padding so points don't sit directly on the walls
        let pX = (maxX - minX) * 0.1 || 1;
        let pY = (maxY - minY) * 0.1 || 1;
        let pZ = (maxZ - minZ) * 0.1 || 1;
        minX -= pX; maxX += pX;
        minY -= pY; maxY += pY;
        minZ -= pZ; maxZ += pZ;

        // Draw a completely manual wireframe bounding box
        const wireframe = {
            x: [
                minX, maxX, maxX, minX, minX, null,
                minX, maxX, maxX, minX, minX, null,
                minX, minX, null, maxX, maxX, null,
                maxX, maxX, null, minX, minX
            ],
            y: [
                minY, minY, maxY, maxY, minY, null,
                minY, minY, maxY, maxY, minY, null,
                minY, minY, null, minY, minY, null,
                maxY, maxY, null, maxY, maxY
            ],
            z: [
                minZ, minZ, minZ, minZ, minZ, null,
                maxZ, maxZ, maxZ, maxZ, maxZ, null,
                minZ, maxZ, null, minZ, maxZ, null,
                minZ, maxZ, null, minZ, maxZ
            ],
            mode: 'lines',
            line: {color: 'rgba(255,255,255,0.1)', width: 1},
            type: 'scatter3d',
            hoverinfo: 'none',
            showlegend: false
        };

        // Draw Custom Anchor Axes that NEVER jump
        const staticAxes = {
            x: [minX, maxX, null, minX, minX, null, minX, minX],
            y: [minY, minY, null, minY, maxY, null, minY, minY],
            z: [minZ, minZ, null, minZ, minZ, null, minZ, maxZ],
            mode: 'lines',
            line: {color: '#94a3b8', width: 4},
            type: 'scatter3d',
            hoverinfo: 'none',
            showlegend: false
        };

        // Draw Custom Static Labels
        const labels = {
            x: [maxX, minX, minX],
            y: [minY, maxY, minY],
            z: [minZ, minZ, maxZ],
            text: ['Case Axis', 'DC Axis', 'LSP Axis'],
            mode: 'text',
            textfont: {color: '#f8fafc', size: 14},
            type: 'scatter3d',
            hoverinfo: 'none',
            showlegend: false
        };

        // Data points
        const trace = {
            x: xData,
            y: yData,
            z: zData,
            mode: 'markers',
            marker: {
                size: 14,
                color: data.map(d => d.wear_depth),
                colorscale: 'Jet',
                showscale: true,
                colorbar: {title: 'Wear Depth', tickfont: {color: '#f8fafc'}, titlefont: {color: '#f8fafc'}},
                opacity: 0.9,
                line: { color: 'rgba(255,255,255,0.5)', width: 1 }
            },
            type: 'scatter3d',
            text: data.map(d => `Trial: ${d.id}<br>Case: ${d.case}<br>DC: ${d.DC}<br>LSP: ${d.lsp}<br>Clearance: ${d.clearance}<br>Wear Depth: ${d.wear_depth}`),
            hoverinfo: 'text'
        };

        const layout = {
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            font: { color: '#f8fafc' },
            margin: { l: 0, r: 0, b: 0, t: 0 },
            dragmode: 'turntable',
            scene: {
                aspectmode: 'cube',
                // HIDE the native jumping axes completely
                xaxis: {visible: false},
                yaxis: {visible: false},
                zaxis: {visible: false},
                camera: {
                    projection: { type: 'orthographic' },
                    up: {x: 0, y: 0, z: 1},
                    center: {x: 0, y: 0, z: 0},
                    eye: {x: 1.5, y: 1.5, z: 1.5}
                }
            }
        };

        Plotly.newPlot(divId, [wireframe, staticAxes, labels, trace], layout, {responsive: true});
    }

    function createBarChart(containerId, data, parameter, title, color) {
        const divId = containerId + '_' + parameter;
        document.getElementById(containerId).innerHTML += `<div id="${divId}" class="chart-box"></div>`;
        const trace = {
            x: data.map(d => `Trial ${d.id}`),
            y: data.map(d => d[parameter]),
            type: 'bar',
            marker: { color: color },
            text: data.map(d => d[parameter]),
            textposition: 'auto',
        };
        const layout = {
            title: { text: title, font: { color: '#f8fafc', size: 16 } },
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            font: { color: '#94a3b8' },
            margin: { t: 40, b: 40, l: 40, r: 20 },
            xaxis: { gridcolor: "rgba(255,255,255,0.1)" },
            yaxis: { gridcolor: "rgba(255,255,255,0.1)" }
        };
        Plotly.newPlot(divId, [trace], layout, {responsive: true, displayModeBar: false});
    }

    function buildSection(gridId, tableId, data) {
        if(data.length === 0) {
            document.getElementById(gridId).innerHTML = "<p style='text-align:center; padding: 50px; color: #94a3b8; grid-column: 1 / -1;'>No data available.</p>";
            document.getElementById(tableId).innerHTML = "";
            return;
        }
        createBarChart(gridId, data, 'lsp', 'LSP', '#3b82f6');
        createBarChart(gridId, data, 'case', 'Case', '#8b5cf6');
        createBarChart(gridId, data, 'DC', 'DC', '#10b981');
        createBarChart(gridId, data, 'clearance', 'Clearance', '#f59e0b');
        createBarChart(gridId, data, 'wear_depth', 'Wear Depth', '#ef4444');

        let tableHTML = "<table><thead><tr><th>Trial ID</th><th>LSP</th><th>Case</th><th>DC</th><th>Clearance</th><th>Wear Depth</th><th>Revs</th><th>Row Count</th></tr></thead><tbody>";
        data.forEach(d => {
            tableHTML += `<tr>
                <td><strong>#${d.id}</strong></td>
                <td>${d.lsp}</td>
                <td>${d.case}</td>
                <td>${d.DC}</td>
                <td>${d.clearance}</td>
                <td><span style="color:var(--warning)">${d.wear_depth}</span></td>
                <td><span style="color:var(--success)">${d.revs}</span></td>
                <td>${d.rows}</td>
            </tr>`;
        });
        tableHTML += "</tbody></table>";
        document.getElementById(tableId).innerHTML = tableHTML;
    }

    create3DPlot('plot3d_rev4', dataRev4);
    buildSection('grid_rev4', 'table_rev4', dataRev4);

    create3DPlot('plot3d_rev5_4000', dataRev5);
    buildSection('grid_rev5', 'table_rev5', dataRev5);
</script>
</body>
</html>
"""

html_content = html_template.replace('__TOTAL_SIMS__', str(total_sims))
html_content = html_content.replace('__REV4_COUNT__', str(len(rev4_sims)))
html_content = html_content.replace('__REV5_COUNT__', str(len(rev5_4000_sims)))
html_content = html_content.replace('__DATA_REV4__', format_data(rev4_sims))
html_content = html_content.replace('__DATA_REV5__', format_data(rev5_4000_sims))

with open(html_path, 'w', encoding='utf-8') as f:
    f.write(html_content)

print(f"HTML Report generated at: {html_path}")
