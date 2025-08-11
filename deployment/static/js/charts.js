// Professional Charts Manager for PneumoDetect Dashboard
// Implements Chart.js with Indian medical reporting standards

class ChartsManager {
    constructor() {
        this.charts = {};
        this.chartData = {
            analyses: [],
            stats: {}
        };
        this.colors = {
            normal: '#10b981',
            pneumonia: '#ef4444',
            primary: '#2563eb',
            secondary: '#06b6d4',
            success: '#10b981',
            warning: '#f59e0b',
            info: '#3b82f6'
        };
        
        console.log('📊 ChartsManager initialized');
    }

    async initializeAllCharts() {
        try {
            console.log('🚀 Initializing all charts...');
            
            // Check if Chart.js is loaded
            if (typeof Chart === 'undefined') {
                console.error('❌ Chart.js is not loaded! Please ensure Chart.js is included before charts.js');
                throw new Error('Chart.js is not loaded');
            }
            
            console.log('✅ Chart.js loaded successfully');
            
            // Set global Chart.js defaults for Indian medical standards
            this.configureChartDefaults();
            
            // Initialize individual charts
            await this.initializeDistributionChart();
            await this.initializeConfidenceChart();
            await this.initializeTimelineChart();
            
            console.log('✅ All charts initialized successfully');
        } catch (error) {
            console.error('❌ Error initializing charts:', error);
            this.showChartError('Failed to initialize charts');
        }
    }

    configureChartDefaults() {
        try {
            // Configure Chart.js defaults for professional medical reports
            Chart.defaults.font.family = "'Inter', 'Segoe UI', 'Roboto', 'Arial', sans-serif";
            Chart.defaults.font.size = 12;
            Chart.defaults.color = '#6b7280';
            Chart.defaults.borderColor = '#e5e7eb';
            Chart.defaults.backgroundColor = 'rgba(37, 99, 235, 0.1)';
            
            // Configure responsive behavior
            Chart.defaults.responsive = true;
            Chart.defaults.maintainAspectRatio = false;
            
            // Configure animation for professional feel
            Chart.defaults.animation.duration = 1000;
            Chart.defaults.animation.easing = 'easeInOutQuart';
            
            console.log('⚙️ Chart.js defaults configured for medical standards');
        } catch (error) {
            console.error('❌ Error configuring Chart.js defaults:', error);
        }
    }

    async loadChartData() {
        try {
            console.log('📡 Loading chart data...');
            
            const response = await fetch('/get_analysis_stats');
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}: ${response.statusText}`);
            }
            
            const data = await response.json();
            this.chartData.stats = data;
            this.chartData.analyses = data.recent_analyses || [];
            
            console.log('📊 Chart data loaded:', {
                totalAnalyses: data.total_analyses,
                recentAnalyses: this.chartData.analyses.length
            });
            
            return data;
        } catch (error) {
            console.error('❌ Error loading chart data:', error);
            // Return mock data for development
            const mockData = {
                total_analyses: 150,
                normal_count: 120,
                pneumonia_count: 30,
                avg_confidence: 0.85,
                recent_analyses: this.generateMockAnalyses()
            };
            this.chartData.stats = mockData;
            this.chartData.analyses = mockData.recent_analyses;
            return mockData;
        }
    }

    generateMockAnalyses() {
        const analyses = [];
        const now = new Date();
        
        for (let i = 0; i < 20; i++) {
            const date = new Date(now.getTime() - (i * 24 * 60 * 60 * 1000));
            const prediction = Math.random() > 0.7 ? 'PNEUMONIA' : 'NORMAL';
            const confidence = 0.7 + Math.random() * 0.3;
            
            analyses.push({
                id: i + 1,
                timestamp: date.toISOString(),
                filename: `chest_xray_${i + 1}.jpg`,
                prediction: prediction,
                confidence: confidence,
                processing_time: (2 + Math.random() * 3).toFixed(2),
                report_id: `report_${i + 1}`
            });
        }
        
        return analyses;
    }

    async initializeDistributionChart() {
        try {
            const canvas = document.getElementById('distributionChart');
            if (!canvas) {
                console.warn('⚠️ Distribution chart canvas not found');
                return;
            }

            const ctx = canvas.getContext('2d');
            
            // Destroy existing chart if it exists
            if (this.charts.distribution) {
                this.charts.distribution.destroy();
            }

            await this.loadChartData();
            
            const normalCount = this.chartData.stats.normal_count || 0;
            const pneumoniaCount = this.chartData.stats.pneumonia_count || 0;
            const total = normalCount + pneumoniaCount;

            if (total === 0) {
                this.showEmptyChart(canvas, 'No analysis data available');
                return;
            }

            this.charts.distribution = new Chart(ctx, {
                type: 'doughnut',
                data: {
                    labels: ['Normal Cases', 'Pneumonia Cases'],
                    datasets: [{
                        data: [normalCount, pneumoniaCount],
                        backgroundColor: [this.colors.normal, this.colors.pneumonia],
                        borderColor: ['#ffffff', '#ffffff'],
                        borderWidth: 3,
                        hoverOffset: 10
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        title: {
                            display: true,
                            text: 'Case Distribution Analysis',
                            font: {
                                size: 16,
                                weight: 'bold'
                            },
                            color: '#374151'
                        },
                        legend: {
                            position: 'bottom',
                            labels: {
                                padding: 20,
                                usePointStyle: true,
                                font: {
                                    size: 12,
                                    weight: '500'
                                }
                            }
                        },
                        tooltip: {
                            callbacks: {
                                label: function(context) {
                                    const label = context.label || '';
                                    const value = context.parsed;
                                    const percentage = ((value / total) * 100).toFixed(1);
                                    return `${label}: ${value} cases (${percentage}%)`;
                                }
                            },
                            backgroundColor: 'rgba(0, 0, 0, 0.8)',
                            titleColor: '#ffffff',
                            bodyColor: '#ffffff',
                            borderColor: '#e5e7eb',
                            borderWidth: 1
                        }
                    },
                    cutout: '60%',
                    animation: {
                        animateRotate: true,
                        duration: 1500
                    }
                }
            });

            console.log('✅ Distribution chart initialized');
        } catch (error) {
            console.error('❌ Error initializing distribution chart:', error);
            this.showChartError('Distribution chart failed to load');
        }
    }

    async initializeConfidenceChart() {
        try {
            const canvas = document.getElementById('confidenceChart');
            if (!canvas) {
                console.warn('⚠️ Confidence chart canvas not found');
                return;
            }

            const ctx = canvas.getContext('2d');
            
            if (this.charts.confidence) {
                this.charts.confidence.destroy();
            }

            if (!this.chartData.analyses || this.chartData.analyses.length === 0) {
                await this.loadChartData();
            }

            const analyses = this.chartData.analyses.slice(-20); // Last 20 analyses
            
            if (analyses.length === 0) {
                this.showEmptyChart(canvas, 'No confidence data available');
                return;
            }

            // Group confidence scores into ranges for Indian medical standards
            const confidenceRanges = {
                'Very High (90-100%)': 0,
                'High (80-89%)': 0,
                'Moderate (70-79%)': 0,
                'Low (60-69%)': 0,
                'Very Low (<60%)': 0
            };

            analyses.forEach(analysis => {
                const confidence = analysis.confidence * 100;
                if (confidence >= 90) confidenceRanges['Very High (90-100%)']++;
                else if (confidence >= 80) confidenceRanges['High (80-89%)']++;
                else if (confidence >= 70) confidenceRanges['Moderate (70-79%)']++;
                else if (confidence >= 60) confidenceRanges['Low (60-69%)']++;
                else confidenceRanges['Very Low (<60%)']++;
            });

            this.charts.confidence = new Chart(ctx, {
                type: 'bar',
                data: {
                    labels: Object.keys(confidenceRanges),
                    datasets: [{
                        label: 'Number of Cases',
                        data: Object.values(confidenceRanges),
                        backgroundColor: [
                            this.colors.success,
                            this.colors.info,
                            this.colors.warning,
                            '#f97316', // orange
                            this.colors.pneumonia
                        ],
                        borderColor: [
                            this.colors.success,
                            this.colors.info,
                            this.colors.warning,
                            '#f97316',
                            this.colors.pneumonia
                        ],
                        borderWidth: 2,
                        borderRadius: 4,
                        borderSkipped: false
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        title: {
                            display: true,
                            text: 'Confidence Level Distribution',
                            font: {
                                size: 16,
                                weight: 'bold'
                            },
                            color: '#374151'
                        },
                        legend: {
                            display: false
                        },
                        tooltip: {
                            callbacks: {
                                label: function(context) {
                                    const total = Object.values(confidenceRanges).reduce((a, b) => a + b, 0);
                                    const percentage = total > 0 ? ((context.parsed.y / total) * 100).toFixed(1) : 0;
                                    return `${context.parsed.y} cases (${percentage}%)`;
                                }
                            },
                            backgroundColor: 'rgba(0, 0, 0, 0.8)',
                            titleColor: '#ffffff',
                            bodyColor: '#ffffff'
                        }
                    },
                    scales: {
                        y: {
                            beginAtZero: true,
                            ticks: {
                                stepSize: 1,
                                color: '#6b7280'
                            },
                            grid: {
                                color: '#f3f4f6'
                            }
                        },
                        x: {
                            ticks: {
                                color: '#6b7280',
                                maxRotation: 45
                            },
                            grid: {
                                display: false
                            }
                        }
                    },
                    animation: {
                        delay: (context) => context.dataIndex * 200,
                        duration: 800
                    }
                }
            });

            console.log('✅ Confidence chart initialized');
        } catch (error) {
            console.error('❌ Error initializing confidence chart:', error);
            this.showChartError('Confidence chart failed to load');
        }
    }

    async initializeTimelineChart() {
        try {
            const canvas = document.getElementById('timelineChart');
            if (!canvas) {
                console.warn('⚠️ Timeline chart canvas not found');
                return;
            }

            const ctx = canvas.getContext('2d');
            
            if (this.charts.timeline) {
                this.charts.timeline.destroy();
            }

            if (!this.chartData.analyses || this.chartData.analyses.length === 0) {
                await this.loadChartData();
            }

            const analyses = this.chartData.analyses;
            
            if (analyses.length === 0) {
                this.showEmptyChart(canvas, 'No timeline data available');
                return;
            }

            // Process timeline data for Indian medical reporting (daily aggregation)
            const timelineData = this.processTimelineData(analyses, 'all');

            this.charts.timeline = new Chart(ctx, {
                type: 'line',
                data: {
                    labels: timelineData.labels,
                    datasets: [
                        {
                            label: 'Normal Cases',
                            data: timelineData.normal,
                            borderColor: this.colors.normal,
                            backgroundColor: this.colors.normal + '20',
                            fill: false,
                            tension: 0.4,
                            pointRadius: 4,
                            pointHoverRadius: 6,
                            pointBackgroundColor: this.colors.normal,
                            pointBorderColor: '#ffffff',
                            pointBorderWidth: 2
                        },
                        {
                            label: 'Pneumonia Cases',
                            data: timelineData.pneumonia,
                            borderColor: this.colors.pneumonia,
                            backgroundColor: this.colors.pneumonia + '20',
                            fill: false,
                            tension: 0.4,
                            pointRadius: 4,
                            pointHoverRadius: 6,
                            pointBackgroundColor: this.colors.pneumonia,
                            pointBorderColor: '#ffffff',
                            pointBorderWidth: 2
                        }
                    ]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    interaction: {
                        intersect: false,
                        mode: 'index'
                    },
                    plugins: {
                        title: {
                            display: true,
                            text: 'Analysis Timeline - Daily Case Distribution',
                            font: {
                                size: 16,
                                weight: 'bold'
                            },
                            color: '#374151'
                        },
                        legend: {
                            position: 'top',
                            labels: {
                                usePointStyle: true,
                                padding: 20,
                                font: {
                                    size: 12,
                                    weight: '500'
                                }
                            }
                        },
                        tooltip: {
                            backgroundColor: 'rgba(0, 0, 0, 0.8)',
                            titleColor: '#ffffff',
                            bodyColor: '#ffffff',
                            borderColor: '#e5e7eb',
                            borderWidth: 1,
                            callbacks: {
                                title: function(context) {
                                    return `Date: ${context[0].label}`;
                                },
                                label: function(context) {
                                    return `${context.dataset.label}: ${context.parsed.y} cases`;
                                }
                            }
                        }
                    },
                    scales: {
                        y: {
                            beginAtZero: true,
                            ticks: {
                                stepSize: 1,
                                color: '#6b7280'
                            },
                            grid: {
                                color: '#f3f4f6'
                            },
                            title: {
                                display: true,
                                text: 'Number of Cases',
                                color: '#374151',
                                font: {
                                    weight: '600'
                                }
                            }
                        },
                        x: {
                            ticks: {
                                color: '#6b7280',
                                maxRotation: 45
                            },
                            grid: {
                                color: '#f9fafb'
                            },
                            title: {
                                display: true,
                                text: 'Date',
                                color: '#374151',
                                font: {
                                    weight: '600'
                                }
                            }
                        }
                    },
                    animation: {
                        duration: 1200,
                        easing: 'easeInOutQuart'
                    }
                }
            });

            console.log('✅ Timeline chart initialized');
        } catch (error) {
            console.error('❌ Error initializing timeline chart:', error);
            this.showChartError('Timeline chart failed to load');
        }
    }

    processTimelineData(analyses, period = 'all') {
        const now = new Date();
        let filteredAnalyses = analyses;

        // Filter by period
        switch (period) {
            case 'today':
                filteredAnalyses = analyses.filter(a => {
                    const date = new Date(a.timestamp);
                    return date.toDateString() === now.toDateString();
                });
                break;
            case 'week':
                const weekAgo = new Date(now.getTime() - 7 * 24 * 60 * 60 * 1000);
                filteredAnalyses = analyses.filter(a => new Date(a.timestamp) >= weekAgo);
                break;
            case 'month':
                const monthAgo = new Date(now.getTime() - 30 * 24 * 60 * 60 * 1000);
                filteredAnalyses = analyses.filter(a => new Date(a.timestamp) >= monthAgo);
                break;
        }

        // Group by date
        const dailyData = {};
        
        filteredAnalyses.forEach(analysis => {
            const date = new Date(analysis.timestamp).toLocaleDateString('en-IN');
            
            if (!dailyData[date]) {
                dailyData[date] = { normal: 0, pneumonia: 0 };
            }
            
            if (analysis.prediction === 'NORMAL') {
                dailyData[date].normal++;
            } else if (analysis.prediction === 'PNEUMONIA') {
                dailyData[date].pneumonia++;
            }
        });

        // Sort dates and prepare chart data
        const sortedDates = Object.keys(dailyData).sort((a, b) => 
            new Date(a.split('/').reverse().join('-')) - new Date(b.split('/').reverse().join('-'))
        );

        return {
            labels: sortedDates,
            normal: sortedDates.map(date => dailyData[date].normal),
            pneumonia: sortedDates.map(date => dailyData[date].pneumonia)
        };
    }

    processConfidenceData(analyses) {
        // Group analyses by confidence ranges
        const confidenceRanges = {
            'Very High (90-100%)': 0,
            'High (80-90%)': 0,
            'Medium (70-80%)': 0,
            'Low (60-70%)': 0,
            'Very Low (<60%)': 0
        };
        
        analyses.forEach(analysis => {
            const confidence = analysis.confidence * 100;
            
            if (confidence >= 90) {
                confidenceRanges['Very High (90-100%)']++;
            } else if (confidence >= 80) {
                confidenceRanges['High (80-90%)']++;
            } else if (confidence >= 70) {
                confidenceRanges['Medium (70-80%)']++;
            } else if (confidence >= 60) {
                confidenceRanges['Low (60-70%)']++;
            } else {
                confidenceRanges['Very Low (<60%)']++;
            }
        });
        
        return {
            labels: Object.keys(confidenceRanges),
            values: Object.values(confidenceRanges)
        };
    }

    showEmptyChart(canvas, message) {
        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        
        ctx.save();
        ctx.fillStyle = '#9ca3af';
        ctx.font = '16px Inter, Arial';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(message, canvas.width / 2, canvas.height / 2);
        ctx.restore();
        
        console.log('📊 Empty chart displayed:', message);
    }

    showChartError(message) {
        console.error('❌ Chart error:', message);
        
        // Show error notification to user
        const errorDiv = document.createElement('div');
        errorDiv.style.cssText = `
            position: fixed;
            top: 20px;
            right: 20px;
            background: #ef4444;
            color: white;
            padding: 12px 20px;
            border-radius: 8px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.3);
            z-index: 10000;
            font-family: Inter, Arial, sans-serif;
            font-size: 14px;
        `;
        errorDiv.textContent = message;
        document.body.appendChild(errorDiv);
        
        // Remove after 5 seconds
        setTimeout(() => {
            if (errorDiv.parentNode) {
                errorDiv.parentNode.removeChild(errorDiv);
            }
        }, 5000);
    }

    async refreshChart(chartType) {
        try {
            console.log('🔄 Refreshing chart:', chartType);
            
            switch (chartType) {
                case 'distribution':
                    await this.initializeDistributionChart();
                    break;
                case 'confidence':
                    await this.initializeConfidenceChart();
                    break;
                case 'timeline':
                    await this.initializeTimelineChart();
                    break;
                default:
                    console.warn('⚠️ Unknown chart type:', chartType);
            }
        } catch (error) {
            console.error('❌ Error refreshing chart:', error);
            this.showChartError(`Failed to refresh ${chartType} chart`);
        }
    }

    async refreshAllCharts() {
        try {
            console.log('🔄 Refreshing all charts...');
            
            // Clear existing data to force reload
            this.chartData = { analyses: [], stats: {} };
            
            await this.loadChartData();
            await this.initializeDistributionChart();
            await this.initializeConfidenceChart();
            await this.initializeTimelineChart();
            
            console.log('✅ All charts refreshed successfully');
        } catch (error) {
            console.error('❌ Error refreshing all charts:', error);
            this.showChartError('Failed to refresh charts');
        }
    }

    updateTimelineChart(period) {
        try {
            console.log('📅 Updating timeline chart for period:', period);
            
            if (!this.charts.timeline || !this.chartData.analyses) {
                console.warn('⚠️ Timeline chart or data not available');
                return;
            }

            const timelineData = this.processTimelineData(this.chartData.analyses, period);
            
            this.charts.timeline.data.labels = timelineData.labels;
            this.charts.timeline.data.datasets[0].data = timelineData.normal;
            this.charts.timeline.data.datasets[1].data = timelineData.pneumonia;
            
            // Update chart title based on period
            const titles = {
                all: 'Analysis Timeline - All Time',
                today: 'Analysis Timeline - Today',
                week: 'Analysis Timeline - This Week',
                month: 'Analysis Timeline - This Month'
            };
            
            this.charts.timeline.options.plugins.title.text = titles[period] || titles.all;
            this.charts.timeline.update('active');
            
            console.log('✅ Timeline chart updated for period:', period);
        } catch (error) {
            console.error('❌ Error updating timeline chart:', error);
            this.showChartError('Failed to update timeline chart');
        }
    }

    // Update charts with new data from dashboard
    updateChartsData(analysesData) {
        try {
            console.log('📊 Updating charts with new data:', analysesData);
            
            // Store the new data
            this.chartData.analyses = analysesData || [];
            
            // Update distribution chart if it exists
            if (this.charts.distribution && analysesData.length > 0) {
                const normalCount = analysesData.filter(a => a.prediction === 'NORMAL').length;
                const pneumoniaCount = analysesData.filter(a => a.prediction === 'PNEUMONIA').length;
                
                this.charts.distribution.data.datasets[0].data = [normalCount, pneumoniaCount];
                this.charts.distribution.update('active');
                console.log('✅ Distribution chart updated');
            }
            
            // Update confidence chart if it exists
            if (this.charts.confidence && analysesData.length > 0) {
                const confidenceData = this.processConfidenceData(analysesData);
                this.charts.confidence.data.labels = confidenceData.labels;
                this.charts.confidence.data.datasets[0].data = confidenceData.values;
                this.charts.confidence.update('active');
                console.log('✅ Confidence chart updated');
            }
            
            // Update timeline chart if it exists
            if (this.charts.timeline && analysesData.length > 0) {
                const timelineData = this.processTimelineData(analysesData, 'all');
                this.charts.timeline.data.labels = timelineData.labels;
                this.charts.timeline.data.datasets[0].data = timelineData.normal;
                this.charts.timeline.data.datasets[1].data = timelineData.pneumonia;
                this.charts.timeline.update('active');
                console.log('✅ Timeline chart updated');
            }
            
            console.log('✅ All charts updated with new data');
        } catch (error) {
            console.error('❌ Error updating charts data:', error);
            this.showChartError('Failed to update charts with new data');
        }
    }

    // Destroy all charts (cleanup)
    destroyAllCharts() {
        try {
            Object.keys(this.charts).forEach(chartKey => {
                if (this.charts[chartKey] && typeof this.charts[chartKey].destroy === 'function') {
                    this.charts[chartKey].destroy();
                    console.log(`✅ Chart destroyed: ${chartKey}`);
                }
            });
            
            this.charts = {};
            this.chartData = { analyses: [], stats: {} };
            
            console.log('✅ All charts destroyed and data cleared');
        } catch (error) {
            console.error('❌ Error destroying charts:', error);
        }
    }
}

// Initialize ChartsManager globally
window.ChartsManager = ChartsManager;

// Wait for DOM and Chart.js to be ready
document.addEventListener('DOMContentLoaded', function() {
    // Check if Chart.js is loaded
    if (typeof Chart === 'undefined') {
        console.error('❌ Chart.js is not loaded! Charts will not work.');
        return;
    }
    
    console.log('✅ ChartsManager class available globally');
});

console.log('📊 Charts manager script loaded - waiting for DOM and Chart.js');