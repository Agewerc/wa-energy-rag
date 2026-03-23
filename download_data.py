"""
Download public PDF documents from WA energy sources.
Sources: AEMO, Energy Policy WA, Clean Energy Council, ERA WA
"""

import os
import requests
import time

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# Curated list of public WA energy documents
DOCUMENTS = [
    # AEMO - WA Wholesale Electricity Market
    (
        "https://aemo.com.au/-/media/files/electricity/wem/planning_and_forecasting/esoo/2024/ey---2024-wem-esoo-reliability-assessment-methodology-report.pdf",
        "AEMO_2024_WEM_ESOO_Reliability_Assessment.pdf",
        "AEMO - 2024 WEM ESOO Reliability Assessment Methodology"
    ),
    (
        "https://www.aemo.com.au/-/media/files/electricity/wem/planning_and_forecasting/esoo/2025/ey---2025-wem-esoo-reliability-assessment-methodology-report.pdf",
        "AEMO_2025_WEM_ESOO_Reliability_Assessment.pdf",
        "AEMO - 2025 WEM ESOO Reliability Assessment Methodology"
    ),
    (
        "https://aemo.com.au/-/media/files/stakeholder_consultation/consultations/wa_wem_consultation_documents/2024/aepc_2024_14/aepc202414-reliability-standard-implementation-v-10-clean--final.pdf",
        "AEMO_2024_Reliability_Standard_Implementation.pdf",
        "AEMO - WEM Reliability Standard Implementation"
    ),
    (
        "https://aemo.com.au/-/media/files/electricity/wem/procedures/2024/wem-procedure--frequency-cooptimised-essential-system-services-accreditation--v20--clean--for-upload.pdf",
        "AEMO_WEM_Frequency_Essential_System_Services.pdf",
        "AEMO - Frequency Co-optimised Essential System Services"
    ),
    (
        "https://www.aemo.com.au/-/media/files/electricity/wem/participant_information/guides-and-useful-information/wems-registration-technical-guide-v42clean.pdf",
        "AEMO_WEM_Registration_Technical_Guide.pdf",
        "AEMO - WEM Registration Technical Data Guide"
    ),
    (
        "https://aemo.com.au/-/media/files/electricity/wem/procedures/2024/certification-of-reserve-capacity-wem-procedure---v100---external---final---marked-up.pdf",
        "AEMO_WEM_Reserve_Capacity_Certification.pdf",
        "AEMO - WEM Certification of Reserve Capacity"
    ),
    (
        "https://www.aemo.com.au/-/media/files/electricity/wem/procedures/2024/wem-procedure---rcm-constraint-formulation-final_clean_.pdf",
        "AEMO_WEM_RCM_Constraint_Formulation.pdf",
        "AEMO - WEM RCM Constraint Formulation Procedure"
    ),
    (
        "https://www.aemo.com.au/-/media/files/stakeholder_consultation/consultations/wa_wem_consultation_documents/2024/aepc_2024_11/wemp-gps-compliance-tests-and-gmps_v30_clean.pdf",
        "AEMO_WEM_GPS_Compliance_Tests.pdf",
        "AEMO - GPS Compliance Tests and Generator Monitoring Plans"
    ),
    # AEMO - Renewable Integration
    (
        "https://www.aemo.com.au/-/media/files/electricity/wem/security_and_reliability/2021/renewable-energy-integration--swis-update.pdf",
        "AEMO_2021_Renewable_Energy_Integration_SWIS.pdf",
        "AEMO - Renewable Energy Integration SWIS Update 2021"
    ),
    (
        "https://aemo.com.au/-/media/files/electricity/wem/security_and_reliability/2019/integrating-utility-scale-renewables-and-der-in-the-swis.pdf",
        "AEMO_2019_Integrating_Renewables_DER_SWIS.pdf",
        "AEMO - Integrating Utility-scale Renewables and DER in the SWIS"
    ),
    (
        "https://www.aemo.com.au/-/media/files/initiatives/engineering-framework/2022/engineering-roadmap-to-100-per-cent-renewables.pdf",
        "AEMO_2022_Engineering_Roadmap_100pct_Renewables.pdf",
        "AEMO - Engineering Roadmap to 100% Renewables"
    ),
    (
        "https://aemo.com.au/-/media/files/major-publications/ris/2020/renewable-integration-study-stage-1.pdf",
        "AEMO_2020_Renewable_Integration_Study_Stage1.pdf",
        "AEMO - Renewable Integration Study Stage 1"
    ),
    # WA Government - Energy Transformation Strategy
    (
        "https://www.wa.gov.au/system/files/2019-08/Energy-Transformation-Strategy.pdf",
        "WA_Gov_Energy_Transformation_Strategy.pdf",
        "WA Government - Energy Transformation Strategy"
    ),
    (
        "https://www.parliament.wa.gov.au/publications/tabledpapers.nsf/displaypaper/3814884cb40c9855a62ad8d948257a770006602d/$file/4884.pdf",
        "WA_Gov_Strategic_Energy_Initiative_2031.pdf",
        "WA Government - Strategic Energy Initiative Energy 2031"
    ),
    # Clean Energy Council
    (
        "https://assets.cleanenergycouncil.org.au/documents/The-future-of-long-duration-energy-storage.pdf",
        "CEC_Future_Long_Duration_Energy_Storage.pdf",
        "Clean Energy Council - Future of Long Duration Energy Storage"
    ),
    (
        "https://assets.cleanenergycouncil.org.au/documents/resources/reports/battery-storage-the-new-clean-peaker.pdf",
        "CEC_Battery_Storage_New_Clean_Peaker.pdf",
        "Clean Energy Council - Battery Storage: The New Clean Peaker"
    ),
    (
        "https://assets.cleanenergycouncil.org.au/documents/consumers/battery-storage-guide-for-consumers.pdf",
        "CEC_Battery_Storage_Guide_Consumers.pdf",
        "Clean Energy Council - Battery Storage Guide for Consumers"
    ),
    # AEMO - WA ESOO & Market Schedules
    (
        "https://www.aemo.com.au/-/media/files/electricity/wem/planning_and_forecasting/esoo/2025/2025-wem-electricity-statement-of-opportunities.pdf",
        "AEMO_2025_WEM_ESOO.pdf",
        "AEMO - 2025 WEM Electricity Statement of Opportunities"
    ),
    (
        "https://www.aemo.com.au/-/media/files/electricity/wem/planning_and_forecasting/esoo/2025/2025-reserve-capacity-information-pack.pdf",
        "AEMO_2025_Reserve_Capacity_Info_Pack.pdf",
        "AEMO - 2025 Reserve Capacity Information Pack"
    ),
    (
        "https://www.aemo.com.au/-/media/files/electricity/wem/procedures/2023/power-system-security---v10.pdf",
        "AEMO_WEM_Power_System_Security.pdf",
        "AEMO - WEM Power System Security Procedure"
    ),
    (
        "https://www.aemo.com.au/-/media/files/electricity/wem/security_and_reliability/operating-protocol-aemo-and-western-power-power-system-security-and-power-system-reliability.pdf",
        "AEMO_Western_Power_Operating_Protocol.pdf",
        "AEMO & Western Power - Operating Protocol for Power System Security and Reliability"
    ),
    # WA Government - DER Roadmap
    (
        "https://www.wa.gov.au/system/files/2022-06/Distributed-Energy-Resources-Roadmap_second-year-update-WEB.pdf",
        "WA_Gov_DER_Roadmap_2022.pdf",
        "WA Government - Distributed Energy Resources Roadmap"
    ),
    # ERA WA - Economic Regulation Authority
    (
        "https://www.erawa.com.au/sites/default/files/22457/Amended-Electricity-Compliance-Reporting-Manual-2022---Clean.PDF",
        "ERA_WA_Electricity_Compliance_Manual.pdf",
        "ERA WA - Electricity Compliance Reporting Manual"
    ),
    (
        "https://www.erawa.com.au/sites/default/files/24517/Energy-Offer-Price-Ceiling-final-determination.PDF",
        "ERA_WA_Energy_Offer_Price_Ceiling.pdf",
        "ERA WA - Energy Offer Price Ceiling Determination"
    ),
    (
        "https://www.erawa.com.au/sites/default/files/24625/wholesale-electricity-market-rules-and-gas-services-information-rules-compliance-report-for-31-dec-2024.PDF",
        "ERA_WA_WEM_Rules_Compliance_Report.pdf",
        "ERA WA - WEM Rules Compliance Report Dec 2024"
    ),
    # Clean Energy Council - Annual Report
    (
        "https://cleanenergycouncil.org.au/getmedia/f40cd064-1427-4b87-afb0-7e89f4e1b3b4/clean-energy-australia-report-2025.pdf",
        "CEC_Clean_Energy_Australia_2025.pdf",
        "Clean Energy Council - Clean Energy Australia Report 2025"
    ),
]


def download_documents():
    """Download all documents to the data directory."""
    os.makedirs(DATA_DIR, exist_ok=True)

    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
    }

    results = {"success": [], "failed": []}

    for url, filename, description in DOCUMENTS:
        filepath = os.path.join(DATA_DIR, filename)

        # Skip if already downloaded
        if os.path.exists(filepath) and os.path.getsize(filepath) > 1000:
            print(f"  [SKIP] {filename} (already exists)")
            results["success"].append(filename)
            continue

        print(f"  [GET]  {description}")
        try:
            response = requests.get(url, headers=headers, timeout=30, allow_redirects=True)
            response.raise_for_status()

            # Verify it's actually a PDF
            if not response.content[:5] == b"%PDF-":
                print(f"  [WARN] {filename} - not a valid PDF, skipping")
                results["failed"].append((filename, "Not a PDF"))
                continue

            with open(filepath, "wb") as f:
                f.write(response.content)

            size_mb = len(response.content) / (1024 * 1024)
            print(f"  [OK]   {filename} ({size_mb:.1f} MB)")
            results["success"].append(filename)

        except Exception as e:
            print(f"  [FAIL] {filename} - {e}")
            results["failed"].append((filename, str(e)))

        # Be polite to servers
        time.sleep(1)

    return results


if __name__ == "__main__":
    print("Downloading WA Energy documents...\n")
    results = download_documents()
    print(f"\nDone: {len(results['success'])} downloaded, {len(results['failed'])} failed")
    if results["failed"]:
        print("\nFailed downloads:")
        for name, error in results["failed"]:
            print(f"  - {name}: {error}")
