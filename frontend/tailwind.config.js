/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        // 主色：青绿 teal（冷静、可信赖），避开被禁的紫色/蓝色
        brand: {
          DEFAULT: '#0F766E',
          light: '#14B8A6',
          bright: '#2DD4BF',
          dark: '#115E59',
          50: '#f0fdfa',
          100: '#ccfbf1',
        },
        // 强调色：暖 amber，用于反馈与交互高亮
        accent: {
          DEFAULT: '#F59E0B',
        },
        // 暖灰背景（保留以兼容旧类）
        surface: {
          DEFAULT: '#F8FAFC',
          muted: '#F1F5F9',
        },
        // 暗色主题 token（Phase 5 设计升级）
        ink: {
          DEFAULT: '#E7EBF3',
          muted: '#97A1B4',
        },
        // 玻璃面板底色 / 发丝边框（rgba 不支持 opacity 修饰符，直接用完整值）
        panel: 'rgba(255,255,255,0.035)',
        'panel-strong': 'rgba(255,255,255,0.06)',
        hairline: 'rgba(255,255,255,0.09)',
      },
      fontFamily: {
        sans: ['Manrope', 'PingFang SC', 'Microsoft YaHei', 'system-ui', 'sans-serif'],
        display: ['Sora', 'PingFang SC', 'Microsoft YaHei', 'system-ui', 'sans-serif'],
      },
      boxShadow: {
        soft: '0 2px 12px -2px rgba(15,118,110,0.12)',
        glow: '0 0 24px -6px rgba(45,212,191,0.45)',
      },
    },
  },
  plugins: [],
}
