import chromadb
from sentence_transformers import SentenceTransformer

SAMPLE_SRS_DOCS = [
    {
        "id": "srs_001",
        "text": (
            "SRS for Hospital Patient Management System (HPMS) — Healthcare Domain. "
            "Purpose: This SRS defines the functional and non-functional requirements for the Hospital Patient Management System, "
            "a comprehensive software application designed to manage patient records, appointments, billing, and inter-departmental communication within a multi-specialty hospital. "
            "Scope: HPMS will cover patient registration, outpatient and inpatient management, laboratory and radiology order tracking, "
            "electronic health record (EHR) maintenance, pharmacy integration, and administrative billing. The system excludes insurance claim adjudication handled by third-party providers. "
            "Definitions: EHR: Electronic Health Record. OPD: Outpatient Department. IPD: Inpatient Department. HIPAA: Health Insurance Portability and Accountability Act. "
            "Product Perspective: HPMS is a standalone web-based system integrated with third-party laboratory systems (HL7 interface), "
            "pharmacy management software, and insurance gateways via RESTful APIs. It replaces the existing paper-based and legacy desktop systems. "
            "User Classes: Hospital administrators, doctors, nurses, lab technicians, pharmacists, and billing clerks. Patients interact with a self-service portal for appointments and reports. "
            "Functional Requirements: FR-01 Create, update, and retrieve patient records including demographics, contact information, and insurance details. "
            "FR-02 Appointment scheduling with conflict detection across all doctors and departments. "
            "FR-03 Doctors can write, sign, and electronically transmit prescriptions directly to the integrated pharmacy module. "
            "FR-04 Generate automated billing statements upon patient discharge, consolidating all services rendered. "
            "FR-05 Lab technicians can receive test orders, enter results, and flag critical values, triggering real-time alerts to ordering physicians. "
            "FR-06 Maintain a complete audit trail of all accesses and modifications to patient records. "
            "Non-Functional Requirements: NFR-01 99.9% uptime and support up to 500 concurrent users. "
            "NFR-02 All patient data encrypted at rest (AES-256) and in transit (TLS 1.3) in compliance with HIPAA. "
            "NFR-03 Patient lookup response time shall not exceed 2 seconds under normal load. "
            "NFR-04 Accessible from major browsers without requiring additional plugins. "
            "Stakeholders: Hospital Administrator, Physicians, Nursing Staff, Lab Technicians, Pharmacists, Billing Department, Patients, IT Department."
        ),
    },
    {
        "id": "srs_002",
        "text": (
            "SRS for Online Banking Portal (OBP) — Finance Domain. "
            "Purpose: This document specifies the requirements for an Online Banking Portal that enables retail bank customers to "
            "perform financial transactions, manage accounts, and access banking services through a secure web and mobile interface. "
            "Scope: The OBP encompasses account management, fund transfers (NEFT, RTGS, IMPS), bill payments, fixed deposit management, "
            "loan applications, and customer support ticketing. Investment and trading functionalities are out of scope. "
            "Definitions: NEFT/RTGS/IMPS: National Electronic / Real-Time Gross / Immediate Payment Service. OTP: One-Time Password. KYC: Know Your Customer. "
            "Product Perspective: The OBP integrates with the bank's core banking system (CBS) via a secure middleware layer, "
            "the national payment gateway (NPCI), and third-party KYC verification APIs. Accessible via responsive web and native mobile applications (iOS/Android). "
            "User Classes: Individual retail customers, joint account holders, bank branch managers, customer service representatives, and system administrators. "
            "Constraints: All financial transactions must comply with RBI guidelines. The system must enforce transaction limits as defined by regulatory mandates. "
            "Functional Requirements: FR-01 Multi-factor authentication combining password and OTP delivered via SMS or authenticator app. "
            "FR-02 View real-time account balances, mini statements, and downloadable detailed statements in PDF and CSV formats. "
            "FR-03 Fund transfers to registered and new beneficiaries via NEFT, RTGS, and IMPS with processing time disclosures. "
            "FR-04 Automated bill payment scheduling for utilities, insurance premiums, and credit cards. "
            "FR-05 Apply for personal loans and home loans online with digital document upload and real-time status tracking. "
            "FR-06 Detect and flag suspicious transactions using rule-based fraud detection, blocking transactions and notifying users. "
            "Non-Functional Requirements: NFR-01 IMPS transaction processing within 3 seconds. "
            "NFR-02 Support 10,000 concurrent sessions and 50,000 transactions per hour at peak load. "
            "NFR-03 All sensitive data tokenized and encrypted using PCI-DSS Level 1 standards. "
            "NFR-04 WCAG 2.1 AA accessibility compliance. "
            "Stakeholders: Retail Customers, Branch Managers, Customer Service Reps, Fraud Analysts, IT Security Team, RBI Compliance Officers, System Admins."
        ),
    },
    {
        "id": "srs_003",
        "text": (
            "SRS for E-Learning Management System (ELMS) — Education Domain. "
            "Purpose: This SRS describes the requirements for an E-Learning Management System that enables educational institutions "
            "and corporate training departments to create, deliver, track, and assess online learning content for geographically distributed learners. "
            "Scope: ELMS covers course creation and authoring, student enrollment, live and recorded lecture delivery, assignment management, "
            "automated and manual assessments, progress tracking, certification generation, and analytics dashboards for instructors and administrators. "
            "Product Perspective: ELMS is a cloud-based SaaS platform integrating with video conferencing APIs (Zoom/WebRTC), "
            "payment gateways for paid courses, third-party identity providers (Google, Microsoft SSO), and SCORM-compliant content packages. "
            "User Classes: Course instructors, students or learners, institutional administrators, content creators, and system support staff. "
            "Assumptions: Students have access to devices with modern browsers and 5 Mbps internet for HD video streaming. SCORM 1.2 and 2004 formats supported. "
            "Functional Requirements: FR-01 Instructors create structured courses with modules, lessons, quizzes, and assignments through a drag-and-drop course builder. "
            "FR-02 Live virtual classrooms with screen sharing, whiteboard, breakout rooms, and attendance tracking. "
            "FR-03 Automated grading for MCQ and true/false assessments, with manual grading workflows for subjective assignments. "
            "FR-04 Progress badges, completion certificates (PDF), and leaderboard rankings based on performance. "
            "FR-05 Adaptive learning recommendations by analyzing student performance patterns and suggesting remedial or advanced content. "
            "FR-06 Real-time admin dashboard showing enrollment rates, course completion rates, and average assessment scores per cohort. "
            "Non-Functional Requirements: NFR-01 Support 25,000 simultaneous active users with video streaming latency under 500ms. "
            "NFR-02 99.5% uptime excluding scheduled maintenance of maximum 4 hours per month. "
            "NFR-03 Comply with FERPA and GDPR for international students. "
            "NFR-04 Fully responsive across desktop, tablet, and mobile with offline content download capability. "
            "Stakeholders: Instructors, Students, Institutional Admins, Content Designers, Parents/Guardians, IT Support, Accreditation Bodies."
        ),
    },
    {
        "id": "srs_004",
        "text": (
            "SRS for Supply Chain and Logistics Tracking System (SCLT) — Logistics Domain. "
            "Purpose: This document specifies the requirements for a Supply Chain and Logistics Tracking System that provides "
            "end-to-end visibility of goods movement from supplier warehouses to final customer delivery, integrating with IoT sensors, fleet management, and ERP systems. "
            "Scope: SCLT encompasses purchase order management, warehouse inventory tracking, fleet dispatch and routing, "
            "real-time shipment tracking via GPS, automated alerts for delays and exceptions, customs documentation, and analytics reporting. "
            "Product Perspective: SCLT acts as middleware integrating supplier ERP systems, GPS/IoT tracking devices embedded in vehicles and shipments, "
            "customs authority APIs, and customer-facing tracking portals. Cloud-hosted microservices architecture. "
            "User Classes: Warehouse managers, fleet dispatchers, logistics coordinators, customs officers, procurement teams, delivery personnel (mobile), and end customers. "
            "Functional Requirements: FR-01 Ingest real-time GPS telemetry from fleet vehicles and display live locations on interactive map with estimated arrival times. "
            "FR-02 Manage purchase orders from creation through goods receipt, tracking status changes and triggering notifications at each milestone. "
            "FR-03 Stock audits, bin location management, and FIFO/FEFO inventory rotation policies. "
            "FR-04 Auto-generate customs and shipping documentation (bill of lading, commercial invoice, packing list) from shipment data. "
            "FR-05 Detect delivery exceptions (delays, route deviations, damage alerts from IoT sensors) and escalate to supervisors automatically. "
            "FR-06 Automated SMS and email notifications at key milestones: order confirmed, dispatched, out for delivery, delivered. "
            "Non-Functional Requirements: NFR-01 GPS tracking updates reflected on map within 30 seconds of transmission. "
            "NFR-02 Handle 100,000 active shipment records and process 5,000 telemetry events per minute without degradation. "
            "NFR-03 99.8% uptime to avoid critical supply chain disruptions. "
            "NFR-04 All inter-system API communications secured with mutual TLS and API key authentication. "
            "Stakeholders: Warehouse Managers, Fleet Dispatchers, Procurement Teams, Customs Officers, Delivery Personnel, End Customers, IT Operations."
        ),
    },
    {
        "id": "srs_005",
        "text": (
            "SRS for E-Commerce Marketplace Platform (EMP) — E-Commerce Domain. "
            "Purpose: This SRS defines the requirements for a multi-vendor E-Commerce Marketplace Platform that enables "
            "third-party sellers to list products and customers to discover, purchase, and receive goods through a unified digital storefront "
            "with integrated payment and logistics management. "
            "Scope: EMP encompasses vendor onboarding, product catalog management, customer-facing search and discovery, cart and checkout, "
            "multi-gateway payment processing, order management, return and refund workflows, and seller and customer analytics dashboards. "
            "Product Perspective: EMP integrates with multiple payment gateways (Razorpay, Stripe), third-party logistics APIs for real-time shipping rates, "
            "SMS/email notification service, recommendation engine, and fraud detection API. Deployed on scalable cloud infrastructure. "
            "User Classes: Buyers, sellers/vendors, marketplace administrators, customer support agents, finance/reconciliation teams, and logistics partners. "
            "Functional Requirements: FR-01 Vendor self-service onboarding portal with KYC documents, bank details, and business registration with automated verification. "
            "FR-02 Product search with filters including category, price range, brand, seller rating, and delivery time using full-text search engine. "
            "FR-03 Single-page checkout supporting multiple payment methods (cards, UPI, net banking, wallets, BNPL) and address autofill. "
            "FR-04 Complete order lifecycle management: placement, payment confirmation, seller fulfilment, dispatch, delivery, and post-delivery feedback. "
            "FR-05 Return and refund initiation within configurable policy window with automated refund processing upon return receipt confirmation. "
            "FR-06 Personalised product recommendation engine on homepage, product pages, and post-purchase screens based on browsing and purchase history. "
            "Non-Functional Requirements: NFR-01 Search results page loads within 1.5 seconds for 95% of queries under peak traffic of 100,000 concurrent users. "
            "NFR-02 Payment transactions processed with PCI-DSS Level 1 compliance using tokenized payment gateways. "
            "NFR-03 99.95% availability during sale events through horizontal auto-scaling. "
            "NFR-04 Support internationalisation (i18n) for at least 5 regional languages and multi-currency display. "
            "Stakeholders: Buyers/Customers, Sellers/Vendors, Marketplace Admin, Customer Support, Finance Team, Logistics Partners, Payment Providers."
        ),
    },
    {
        "id": "srs_006",
        "text": (
            "SRS for Smart Agriculture Monitoring System (SAMS) — Agriculture / IoT Domain. "
            "Purpose: This SRS defines the requirements for a Smart Agriculture Monitoring System that collects environmental and soil data "
            "from IoT sensor networks deployed across farmland, provides AI-driven crop health analysis, and enables remote actuation of "
            "irrigation and fertilisation systems via a mobile and web dashboard. "
            "Scope: SAMS covers IoT device management, real-time sensor data ingestion (soil moisture, temperature, humidity, pH, light intensity), "
            "crop health monitoring using drone imagery analysis, automated irrigation control, pest and disease detection alerts, and yield prediction analytics. "
            "Product Perspective: SAMS is a cloud-IoT platform with edge gateways deployed on-farm, a cloud data pipeline (MQTT/AMQP), "
            "a machine learning inference engine for image analysis, and a multi-tenant web and mobile application for farmers and agronomists. "
            "User Classes: Individual farmers, corporate farm managers, agronomists, irrigation engineers, and government agricultural extension officers. "
            "Functional Requirements: FR-01 Collect sensor readings (soil moisture, pH, temperature, humidity) at configurable intervals (minimum 5 minutes) and store time-series data in cloud. "
            "FR-02 Remotely activate or schedule irrigation zones based on soil moisture thresholds defined per crop type. "
            "FR-03 Process drone-captured multispectral images to generate NDVI maps highlighting crop stress zones as heat maps on dashboard. "
            "FR-04 AI model identifies visible pest infestations or disease symptoms from drone imagery and generates alerts with recommended interventions. "
            "FR-05 Integrate weather forecast APIs for 7-day advisories and adjust automated irrigation schedules based on predicted rainfall. "
            "FR-06 Generate seasonal yield prediction reports using historical data, current crop health indices, and weather patterns. "
            "Non-Functional Requirements: NFR-01 Operate with intermittent connectivity using edge buffering to store up to 72 hours of sensor data locally before cloud sync. "
            "NFR-02 Critical irrigation commands executed within 10 seconds of dispatch from application to field actuator. "
            "NFR-03 Mobile app functions in low-bandwidth environments (2G/3G) with data-optimised payloads and progressive loading. "
            "NFR-04 Pest/disease detection model achieves minimum precision of 85% on validated crop-disease image dataset. "
            "Stakeholders: Farmers, Farm Managers, Agronomists, Irrigation Engineers, Government Extension Officers, IoT Hardware Vendors."
        ),
    },
    {
        "id": "srs_007",
        "text": (
            "SRS for Smart City Traffic Management System (SCTMS) — Smart City Domain. "
            "Purpose: This SRS describes requirements for a Smart City Traffic Management System that dynamically optimises traffic signal timings, "
            "monitors road conditions through sensor and camera networks, manages incident response, and provides citizens with real-time traffic information. "
            "Scope: SCTMS covers adaptive traffic signal control, CCTV-based vehicle counting and speed monitoring, incident detection and emergency vehicle prioritisation, "
            "integration with navigation apps (Google Maps/Waze APIs), and a traffic operations centre dashboard. "
            "Product Perspective: SCTMS is a city-wide platform connecting edge processing units at traffic intersections, a central command server, "
            "ANPR cameras, loop detectors, and public information display boards. Interfaces with emergency services dispatch systems and city GIS platforms. "
            "User Classes: Traffic operations centre (TOC) operators, traffic police officers, emergency services dispatchers, municipal transport planners, and citizens. "
            "Functional Requirements: FR-01 Dynamically adjust traffic signal timings at monitored intersections every 90 seconds based on real-time vehicle density data. "
            "FR-02 Detect traffic incidents (accidents, breakdowns, wrong-way driving) from camera feeds using computer vision and alert TOC operators within 60 seconds. "
            "FR-03 Create green corridor for emergency vehicles by pre-clearing signals on designated route upon receiving emergency vehicle alert. "
            "FR-04 TOC operators can override automatic signal control at any intersection and manually set phases via command dashboard. "
            "FR-05 Publish real-time congestion data to public API consumed by navigation apps and dynamic message signs. "
            "FR-06 Generate daily and weekly traffic flow analytics reports including peak hour analysis, bottleneck identification, and incident frequency maps. "
            "Non-Functional Requirements: NFR-01 Signal control commands propagate to field controllers within 500 milliseconds. "
            "NFR-02 Continuous 24/7/365 operation with failover ensuring less than 30 seconds disruption during primary server failure. "
            "NFR-03 Video feeds retained for 30 days with role-based access control. "
            "NFR-04 Incident detection algorithm achieves false positive rate less than 5%. "
            "Stakeholders: TOC Operators, Traffic Police, Emergency Services, Municipal Planners, Citizens/Commuters, Navigation App Partners."
        ),
    },
    {
        "id": "srs_008",
        "text": (
            "SRS for Human Resource Management System (HRMS) — HR Domain. "
            "Purpose: This SRS specifies requirements for a comprehensive Human Resource Management System that automates core HR processes "
            "including recruitment, employee lifecycle management, payroll processing, performance management, and learning and development tracking for mid-to-large enterprises. "
            "Scope: HRMS covers applicant tracking and recruitment, employee onboarding, master data management, leave and attendance management, "
            "payroll with statutory compliance, appraisal and goal management, training tracking, and HR analytics. Integration with biometric attendance hardware and accounting ERP included. "
            "Product Perspective: HRMS is a multi-tenant SaaS system integrating with biometric devices (via SDK), accounting ERP systems (SAP/Tally via APIs), "
            "government statutory portals (EPFO, ESIC), job portals (Naukri, LinkedIn), and background verification service providers. "
            "User Classes: HR managers, recruiters, payroll officers, department managers (appraisal workflows), employees (self-service), and C-suite executives (analytics access). "
            "Functional Requirements: FR-01 Applicant tracking module with job requisitions, multi-stage interview pipelines, resume parsing with AI-based candidate ranking, and offer letter generation. "
            "FR-02 Employee self-service portal to apply for leaves, view payslips, update personal information, and access company policies. "
            "FR-03 Payroll engine calculates monthly salaries including variable pay, deductions (TDS, PF, ESIC), and reimbursements, generating payslips and bank transfer files. "
            "FR-04 Attendance capture via biometric device integration, mobile geo-fenced check-in, and manual HR override with overtime calculation rules. "
            "FR-05 Performance module supporting goal-setting (OKR/KRA framework), 360-degree feedback collection, and calibration workflows for annual appraisals. "
            "FR-06 HR analytics providing attrition risk scores, headcount trends, diversity metrics, and recruitment funnel analysis on configurable dashboards. "
            "Non-Functional Requirements: NFR-01 Payroll processing for up to 10,000 employees completes within 30 minutes. "
            "NFR-02 Comply with India's DPDP Act 2023 and GDPR for international entities. "
            "NFR-03 Role-based access control ensuring payroll data accessible only to authorised finance and HR personnel. "
            "NFR-04 System Usability Scale (SUS) score above 75 in user acceptance testing with non-technical HR staff. "
            "Stakeholders: HR Managers, Recruiters, Payroll Officers, Department Managers, Employees, Finance Team, Executive Leadership."
        ),
    },
    {
        "id": "srs_009",
        "text": (
            "SRS for Legal Case Management System (LCMS) — Legal Domain. "
            "Purpose: This SRS describes the requirements for a Legal Case Management System designed for law firms and corporate legal departments "
            "to manage the complete lifecycle of legal matters, from client intake through document management, court hearing scheduling, billing, and case closure. "
            "Scope: LCMS covers client and matter intake, secure document repository, hearing and deadline calendaring, time-tracking and billing, "
            "task and workflow automation, court filing integration, conflict-of-interest checks, and legal analytics reporting. "
            "Product Perspective: LCMS integrates with e-Court filing portals, document signing APIs (DocuSign), accounting software for billing reconciliation, "
            "and legal research databases. Deployed on private cloud with end-to-end encryption for client confidentiality. "
            "User Classes: Senior advocates, associate lawyers, paralegals, legal secretaries, billing administrators, and managing partners with firm-wide analytics access. "
            "Functional Requirements: FR-01 Automated conflict-of-interest checks against existing client and adverse party records when a new matter is opened. "
            "FR-02 Version-controlled document repository with access logging, document tagging, full-text search, and checklist-based organisation. "
            "FR-03 Calendaring module tracking court hearing dates, filing deadlines, and statute of limitations dates with automated reminders 30, 7, and 1 day before each event. "
            "FR-04 Attorneys and paralegals record time entries against matters; billing module generates detailed invoices in configurable formats. "
            "FR-05 Workflow automation for standard matter types (civil litigation, contract review) defining sequential task assignments to team members. "
            "FR-06 Managing partners access real-time dashboard showing matter status distributions, unbilled hours, realization rates, and attorney utilisation metrics. "
            "Non-Functional Requirements: NFR-01 All client and case data encrypted at rest using AES-256 with matter-level permissions ensuring attorney-client privilege. "
            "NFR-02 Document full-text search returns results within 3 seconds across a repository of up to 1 million documents. "
            "NFR-03 Audit trail of all document accesses, modifications, and user actions retained for minimum 7 years for compliance. "
            "NFR-04 Offline access to downloaded matter documents via desktop client with sync-on-reconnect capability. "
            "Stakeholders: Senior Advocates, Associate Lawyers, Paralegals, Legal Secretaries, Billing Admins, Managing Partners, Clients."
        ),
    },
    {
        "id": "srs_010",
        "text": (
            "SRS for Home Automation and IoT Platform (HAIP) — IoT / Smart Home Domain. "
            "Purpose: This SRS specifies requirements for a Home Automation and IoT Platform enabling homeowners to centrally monitor and control "
            "smart home devices including lighting, HVAC, security cameras, door locks, appliances, and energy meters through a unified mobile and voice-controlled interface. "
            "Scope: HAIP covers device discovery and pairing (Zigbee, Z-Wave, Wi-Fi, Matter protocol), scene and automation creation, "
            "real-time device status monitoring, energy consumption analytics, security alerts, remote access, and voice assistant integration (Alexa, Google Assistant). "
            "Product Perspective: HAIP consists of a local hub (Raspberry Pi-class hardware) for low-latency local control, a cloud relay for remote access, "
            "and mobile apps (iOS/Android). Supports Matter/Thread, Zigbee 3.0, Z-Wave Plus, and Wi-Fi device protocols through a unified abstraction layer. "
            "User Classes: Primary homeowners (admin), household members (standard users), guest users (temporary restricted access), and installers/technicians for device provisioning. "
            "Functional Requirements: FR-01 Discover and pair new smart devices via automatic network scanning or QR code within 60 seconds. "
            "FR-02 Create automation routines combining triggers (time, sensor values, geofencing) with multi-device actions using a visual workflow builder. "
            "FR-03 Security cameras provide live streaming (1080p) and store motion-triggered clips with person and vehicle detection labelling. "
            "FR-04 Energy dashboard displays real-time power consumption per device and circuit, historical trends, and cost estimates based on configurable tariff rates. "
            "FR-05 Push notifications and optional SMS alerts for security events including door/window open while away, motion detected, and smoke alarm triggered. "
            "FR-06 Control all devices via natural language voice commands through integrated Alexa and Google Assistant skill/action integrations. "
            "Non-Functional Requirements: NFR-01 Local device commands execute within 200 milliseconds when home hub is reachable, independent of internet connectivity. "
            "NFR-02 All cloud communications use TLS 1.3 and per-device certificate authentication; no shared secrets. "
            "NFR-03 Core local automations continue during internet outages, resuming cloud synchronisation upon reconnection. "
            "NFR-04 Support minimum 250 simultaneously connected devices per home hub without performance degradation. "
            "Stakeholders: Homeowners, Household Members, Smart Home Installers, Device Manufacturers, Voice Platform Partners, Energy Utilities."
        ),
    },
    {
        "id": "srs_011",
        "text": (
            "SRS for Multiplayer Online Gaming Platform (MOGP) — Gaming Domain. "
            "Purpose: This SRS defines requirements for a Multiplayer Online Gaming Platform that provides backend infrastructure, matchmaking, "
            "social features, in-game economy management, anti-cheat systems, and analytics for massively multiplayer online games across PC and mobile platforms. "
            "Scope: MOGP covers player identity and authentication, matchmaking and session management, real-time game state synchronisation, "
            "in-game store and virtual currency, player progression and leaderboards, clan/guild social systems, anti-cheat detection, and game developer SDK and APIs. "
            "Product Perspective: MOGP is a platform-as-a-service (PaaS) providing game developers with server infrastructure, SDKs (Unity, Unreal, native mobile), "
            "and web dashboards. Uses globally distributed server fleet with regional edge nodes to minimise latency. "
            "User Classes: Game players, game developers integrating via SDK, platform administrators, game masters handling live operations, and community moderators. "
            "Functional Requirements: FR-01 Matchmaking service pairs players based on skill rating (ELO/MMR), latency, preferred game mode, and party composition within configurable wait-time. "
            "FR-02 Synchronise game state across all session participants at minimum 20 times per second with server-authoritative validation of player actions. "
            "FR-03 In-game store supports virtual currency purchase, virtual item listings, time-limited offers, and bundle packs with inventory persistence. "
            "FR-04 Anti-cheat system detects anomalous player behaviour patterns (speed hacks, aim bots, teleportation) using statistical analysis and flags accounts. "
            "FR-05 Players can form clans, invite members, communicate via in-platform chat, and compete in clan-vs-clan tournament brackets. "
            "FR-06 Live operations dashboard showing concurrent players, server health, match completion rates, and revenue analytics for game developers. "
            "Non-Functional Requirements: NFR-01 Player-to-server latency below 80ms for 95% of active players within a supported region. "
            "NFR-02 Auto-scale server capacity to support 10x spike in concurrent players within 5 minutes during peak events. "
            "NFR-03 In-game purchases and virtual currency transactions are ACID-compliant, preventing duplication or loss under any failure. "
            "NFR-04 Content moderation system screens in-game chat messages and blocks violations within 500 milliseconds. "
            "Stakeholders: Game Players, Game Developers, Platform Admins, Game Masters, Community Moderators, Payment Partners."
        ),
    },
    {
        "id": "srs_012",
        "text": (
            "SRS for Travel Booking and Itinerary Management System (TBIS) — Travel Domain. "
            "Purpose: This SRS specifies the requirements for a Travel Booking and Itinerary Management System that allows individual and corporate travellers "
            "to search, compare, and book flights, hotels, car rentals, and activities, while managing complete trip itineraries, expense tracking, and travel document storage. "
            "Scope: TBIS covers GDS-integrated flight search and booking, hotel inventory aggregation, car rental APIs, activity marketplace, "
            "AI-powered itinerary planning, expense management with receipt scanning, travel document vault, and corporate travel policy compliance engine. "
            "Product Perspective: TBIS aggregates inventory via GDS integrations (Amadeus, Sabre), hotel channel managers, and activity APIs. "
            "Integrates with corporate ERP systems for expense reconciliation, foreign exchange rate APIs, visa information databases, and airline/hotel loyalty programme APIs. "
            "User Classes: Leisure travellers, corporate business travellers, travel managers, travel agents, and expense auditors within corporate finance teams. "
            "Functional Requirements: FR-01 Unified search interface returning ranked flight, hotel, and package options from all integrated suppliers within 3 seconds. "
            "FR-02 AI itinerary assistant generates day-by-day travel plans based on destination, duration, interests, and budget with bookable activity recommendations. "
            "FR-03 Corporate travel bookings validated against company travel policy in real time, flagging or blocking non-compliant bookings with approval workflows. "
            "FR-04 Proactive alerts for flight status changes, gate changes, delays, and cancellations with automated rebooking options presented in-app. "
            "FR-05 Expense module with receipt scanning, OCR-based auto-categorisation, multi-currency conversion, and one-click expense report submission. "
            "FR-06 Secure document vault storing passports, visas, travel insurance, and vaccination records with expiry-date reminders 90 and 30 days before expiration. "
            "Non-Functional Requirements: NFR-01 Search results cached and refreshed every 5 minutes; live fare rechecked at booking time to prevent price discrepancies. "
            "NFR-02 All stored travel documents encrypted with AES-256; document access requires re-authentication with biometrics on mobile. "
            "NFR-03 Offline mode for itinerary access, booking confirmation retrieval, and document vault, synchronising upon connectivity restoration. "
            "NFR-04 Payment processing in 10+ currencies with real-time FX rates from primary and failover exchange rate providers. "
            "Stakeholders: Leisure Travellers, Business Travellers, Travel Managers, Travel Agents, Corporate Finance, GDS/Airline Partners, Hotel Partners."
        ),
    },
    {
        "id": "srs_013",
        "text": (
            "SRS for Cybersecurity Incident Response System (CIRS) — Security Domain. "
            "Purpose: This SRS defines requirements for a Cybersecurity Incident Response System that provides Security Operations Centre (SOC) teams "
            "with capabilities for threat detection, incident triage, investigation, automated response orchestration, and post-incident reporting in enterprise environments. "
            "Scope: CIRS covers SIEM integration for log aggregation and correlation, threat intelligence feed ingestion, alert triage and prioritisation, "
            "incident lifecycle management, SOAR playbook automation, forensic artifact collection, and regulatory compliance reporting (ISO 27001, NIST CSF). "
            "Product Perspective: CIRS integrates with SIEM platforms (Splunk, IBM QRadar), endpoint detection agents (CrowdStrike, SentinelOne), "
            "network monitoring tools, threat intelligence platforms (MISP, VirusTotal), ITSM systems (ServiceNow), and communication tools. "
            "User Classes: SOC analysts (Tier 1/2/3), incident response managers, CISO and executive leadership, IT infrastructure teams, and compliance officers. "
            "Functional Requirements: FR-01 Ingest, normalise, and correlate security events from SIEM, endpoint, and network sources with rule-based and ML-based detection for prioritised alerts. "
            "FR-02 Create, assign, escalate, and close incidents with full activity timeline, evidence attachments, and structured classification (MITRE ATT&CK mapping). "
            "FR-03 SOAR module executes automated response playbooks for common attack scenarios (phishing, ransomware, brute force) including account isolation and IP blocking. "
            "FR-04 Enrich alerts with threat intelligence context (IOC reputation, CVE details, actor attribution) from configured threat feed integrations. "
            "FR-05 Initiate remote forensic collection from compromised endpoints including process lists, network connections, registry snapshots, and memory dumps. "
            "FR-06 Post-incident reports auto-generated with timeline reconstruction, root cause analysis template, affected asset inventory, and remediation action tracking. "
            "Non-Functional Requirements: NFR-01 Alert pipeline processes up to 100,000 events per second with enrichment and correlation latency not exceeding 10 seconds. "
            "NFR-02 All system access requires MFA; privileged access to sensitive investigation data is time-bound and session-recorded. "
            "NFR-03 Raw log data and incident records retained for minimum 12 months hot storage and 7 years cold archive for compliance. "
            "NFR-04 Operates in air-gapped deployment mode for high-security environments with manual threat feed update mechanisms. "
            "Stakeholders: SOC Analysts (T1/T2/T3), IR Managers, CISO, IT Infrastructure, Compliance Officers, Executive Leadership."
        ),
    },
    {
        "id": "srs_014",
        "text": (
            "SRS for Telemedicine Consultation Platform (TCP) — Healthcare / Telecom Domain. "
            "Purpose: This SRS specifies requirements for a Telemedicine Consultation Platform enabling patients to consult licensed physicians remotely "
            "via secure video, audio, or chat channels, with integrated e-prescriptions, diagnostic report sharing, appointment management, and insurance claim submission. "
            "Scope: TCP covers patient registration and health profile, symptom checker and triage, doctor discovery and appointment booking, "
            "HIPAA-compliant video consultations, e-prescription generation and pharmacy dispatch, diagnostic report upload and AI-assisted pre-analysis, "
            "and insurance pre-authorisation workflows. "
            "Product Perspective: TCP integrates with hospital HIS systems via HL7 FHIR APIs, pharmacy networks for e-prescription fulfilment, "
            "insurance TPA portals, diagnostic lab portals, a WebRTC-based video engine, and an AI symptom analysis model. Available as web platform and iOS/Android apps. "
            "User Classes: Patients, registered medical practitioners, specialist doctors, platform administrators, pharmacy partners, insurance coordinators, and diagnostic lab partners. "
            "Functional Requirements: FR-01 Digital health intake form including chief complaint, current medications, allergies, and vitals before each consultation. "
            "FR-02 Match patients to available doctors by specialty, language preference, availability, and insurance panel membership with estimated wait times. "
            "FR-03 End-to-end encrypted WebRTC video consultations with recording stored (with patient consent) in EHR for 90 days. "
            "FR-04 Digital prescriptions digitally signed and transmitted directly to patient's chosen pharmacy for fulfilment. "
            "FR-05 Patients upload diagnostic reports with AI-powered pre-analysis surfacing key abnormal values as summary for physician review. "
            "FR-06 Submit insurance pre-authorisation requests to TPAs and track claim status, displaying patient liability estimates before consultation. "
            "Non-Functional Requirements: NFR-01 Video consultation maintains minimum 720p at 30fps on 2 Mbps connections with adaptive bitrate for lower bandwidth. "
            "NFR-02 All patient health data complies with HIPAA, India's ABDM standards, and stored in country of patient residence. "
            "NFR-03 Queue incoming consultation requests with accurate wait times, ensuring no patient request is lost during peak demand. "
            "NFR-04 AI symptom checker achieves triage accuracy of 90% or more compared to physician-assigned urgency levels. "
            "Stakeholders: Patients, General Practitioners, Specialist Doctors, Pharmacy Partners, Insurance/TPA, Diagnostic Labs, Platform Admins."
        ),
    },
    {
        "id": "srs_015",
        "text": (
            "SRS for University Examination Management System (UEMS) — Education / Administration Domain. "
            "Purpose: This SRS defines requirements for a University Examination Management System that manages the complete examination lifecycle "
            "for a multi-faculty university, from examination scheduling and hall ticket generation through online and offline examination delivery, "
            "answer script management, results processing, and grade publication with dispute resolution workflows. "
            "Scope: UEMS covers student examination eligibility verification, timetable management, hall ticket generation, secure question paper management, "
            "online proctored examination delivery, physical answer script tracking (barcode-based), marks entry and moderation, result computation with grade rules, "
            "transcript generation, and grievance redressal. "
            "Product Perspective: UEMS integrates with the university's student information system (SIS) for enrollment and academic records, "
            "the finance system for fee clearance verification, a secure question paper printing facility API, an online proctoring service, "
            "and the government university results portal for affiliated colleges. "
            "User Classes: Students, faculty members (question paper setting, marks entry), examination controllers, evaluation centre staff, "
            "hall supervisors, results section officers, and university registrar with oversight access. "
            "Constraints: Question papers are classified documents requiring strict access controls with time-locked release. "
            "All examination data must comply with state university act regulations and UGC guidelines. "
            "Functional Requirements: FR-01 Verify student examination eligibility by checking minimum attendance, fee clearance status, and academic standing before generating hall tickets. "
            "FR-02 Auto-generate examination timetables considering faculty, course-student mappings, and room capacity with manual override for examination controller. "
            "FR-03 Encrypted question paper upload by authorised faculty, accessible only to printing officers at configurable time-lock prior to exam. "
            "FR-04 Online examinations with browser lockdown, AI-powered proctoring (face detection, tab-switching alerts, object detection), and randomised question ordering. "
            "FR-05 Physical answer scripts assigned anonymous barcode identifiers; evaluators mark without visibility of student identity until post-moderation. "
            "FR-06 Results engine applies configurable grading rules (absolute/relative grading, grace marks, back paper policies) and publishes digitally signed grade sheets. "
            "FR-07 Students apply for revaluation or photocopy of answer scripts within defined window with status tracking and automated fee deduction. "
            "Non-Functional Requirements: NFR-01 Online examination module supports 20,000 simultaneous examinees with question delivery latency under 1 second and auto-save every 30 seconds. "
            "NFR-02 Question papers encrypted with AES-256 and time-locked keys managed by hardware security module (HSM). "
            "NFR-03 Results processing completes grade computation for 50,000 students across all courses within 2 hours of marks entry closure. "
            "NFR-04 Examination data including question papers and answer scripts retained for minimum 5 years per university archival policy. "
            "NFR-05 Role-segregation ensuring no single user can access both question paper setting and marks entry for the same examination. "
            "Stakeholders: Students, Faculty Members, Exam Controllers, Evaluation Centre Staff, Hall Supervisors, Results Officers, University Registrar, Affiliated Colleges."
        ),
    },
]


class RAGService:
    def __init__(self):
        self._model = None
        self._collection = None
        self._client = None

    def _ensure_initialized(self):
        if self._model is not None:
            return
        self._model = SentenceTransformer("all-MiniLM-L6-v2")
        self._client = chromadb.Client()
        try:
            self._collection = self._client.get_collection("srs_examples")
        except Exception:
            self._collection = self._client.create_collection("srs_examples")
            docs = [doc["text"] for doc in SAMPLE_SRS_DOCS]
            ids = [doc["id"] for doc in SAMPLE_SRS_DOCS]
            embeddings = self._model.encode(docs).tolist()
            self._collection.add(documents=docs, ids=ids, embeddings=embeddings)

    def retrieve_similar(self, query: str, n_results: int = 2) -> str:
        self._ensure_initialized()
        query_embedding = self._model.encode([query]).tolist()
        results = self._collection.query(
            query_embeddings=query_embedding, n_results=n_results
        )
        if results and results["documents"]:
            return "\n\n---\n\n".join(results["documents"][0])
        return ""


rag_service = RAGService()
